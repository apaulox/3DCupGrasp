"""Verify and evaluate the contact-ranking variant against the pinned 525/546 model."""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from common.catalog import DATA, samples, scene_folder
from common.public_io import load_observations
from common.request import parse_request
from common.validation import evaluate_predictions, evaluate_saved_picking
from experiments.cupgraph_clip_graspcritic.activate import standalone
from experiments.cupgraph_grasp_contact.inference import Predictor, BASELINE, VIEWS
from experiments.cupgraph_grasp_contact.label_train import EXP, read, save, sha
from experiments.cupgraph_graspcritic_v2.inference import pixel_to_world

BASE_RESULTS = (ROOT / "experiments/cupgraph_clip_graspcritic/runs/20261130_202613_573950"
                / "ungated_predictions/picking_20261130_204236_775543/records.json")
POLICY = BASELINE.parent / "cupgraph_clip_top_policy.json"
DIRECT_CLIP = BASELINE.parent / "cupgraph_clip_vit_b32.pt"


def embedded_source():
    old = standalone().rstrip()
    module = (EXP / "inference.py").read_text(encoding="utf-8")
    lines = module.splitlines(keepends=True)
    keys = {"EXP", "ROOT", "BASELINE"}
    for node in reversed(ast.parse(module).body):
        imports_base = isinstance(node, ast.ImportFrom) and (node.module or "").startswith("experiments.")
        sets_path = isinstance(node, ast.Assign) and any(isinstance(k, ast.Name) and k.id in keys for k in node.targets)
        if imports_base or sets_path:
            del lines[node.lineno-1:node.end_lineno]
    module = "".join(lines)
    original = ('super().__init__(checkpoint, device, policy_path=checkpoint.parent / "cupgraph_clip_top_policy.json",\n'
                '                         grasp_modes=("ungated",))')
    assert module.count(original) == 1
    module = module.replace(original, "super().__init__(checkpoint, device)")
    source = old + "\n\nClipPredictor = Predictor\nBASELINE = DEFAULT_CHECKPOINT\n\n" + module
    compile(source, "cafe.inference", "exec")
    return source


def verify_point(pred, obs):
    if pred["status"] == "NO_PICK":
        assert set(pred) == {"status","reason"}
        return
    assert pred["status"] == "PICK"
    assert set(pred) == {"status","selected_view","pixel_uv","world_xyz_m"}
    u,v = pred["pixel_uv"]
    g = obs[pred["selected_view"]]["geometry"]
    assert g["depth_valid"][v,u]
    np.testing.assert_allclose(pred["world_xyz_m"], pixel_to_world([u,v], g["depth_m"][v,u], g),
                               atol=1e-9, rtol=0)


def verify(run, device, model):
    def deny(*args, **kwargs):
        raise RuntimeError("Inference attempted network access")

    assert sha(DIRECT_CLIP) == sha(ROOT / "experiments/cupgraph_foundation/weights/ViT-B-32.pt")
    ns = {}
    exec(compile(embedded_source(), "cafe.inference", "exec"), ns)
    scenarios = {}
    for row in samples(3, "train", DATA):
        if row["scene_id"] not in {v["scene_id"] for v in scenarios.values()}:
            scenarios.setdefault(row["level"], row)
        if len(scenarios) == 3:
            break
    verified = []
    with patch("socket.create_connection", deny), patch("socket.socket.connect", deny):
        notebook = ns["Predictor"](BASELINE, device, ranker_path=run / "contact_ranker.pth")
        for row in scenarios.values():
            obs = load_observations(row, DATA)
            request = parse_request(row["request"]["text"])
            pred = model.predict(obs, request)
            assert pred == notebook.predict(obs, request), row["sample_id"]
            assert model.last_rank == notebook.last_rank, row["sample_id"]
            verify_point(pred, obs)
            verified.append(row["sample_id"])
    save(run / "verification.json", {"offline_notebook_matches_experiment": verified,
                                    "output_is_one_sensor_depth_point": True})


class CachedPredictor(Predictor):
    """Cache only exact public observations, which can repeat across requests."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.key = None
        self.context = None
        self.grasps = {}

    def scene_features(self, observations):
        key = hashlib.blake2b(digest_size=20)
        for view in VIEWS:
            obs = observations[view]
            planes = [obs["rgb"], *(obs["geometry"][name] for name in
                       ("depth_m", "depth_valid", "K", "camera_to_world"))]
            for plane in planes:
                plane = np.ascontiguousarray(plane)
                key.update(repr((plane.shape, plane.dtype.str)).encode("ascii"))
                key.update(memoryview(plane))
        digest = key.digest()
        if digest != self.key:
            self.context = super().scene_features(observations)
            self.key = digest
            self.grasps = {}
        return self.context

    def grasp(self, observations, scene, cup):
        key = cup["candidate_id"]
        if key not in self.grasps:
            prediction, detail, variants = super().grasp(observations, scene, cup)
            self.grasps[key] = (prediction.copy(), detail, variants, self.last_rank)
        pred, detail, variants, self.last_rank = self.grasps[key]
        return pred.copy(), detail, variants


class Trace:
    def __init__(self, model, stream):
        self.model = model
        self.stream = stream

    def predict(self, obs, request):
        pred = self.model.predict(obs, request)
        verify_point(pred, obs)
        line = {"selected_cup":self.model.last_debug.get("selected_candidate"), **self.model.last_rank}
        self.stream.write(json.dumps(line, allow_nan=False)+"\n")
        self.stream.flush()
        return pred


def part_for(prediction, labeled):
    if prediction["status"] == "NO_PICK":
        return "no_pick"
    from PIL import Image

    view = prediction["selected_view"]
    with Image.open(labeled / read(labeled / "points.json")[view]["target_parts"]) as mask:
        return ("off_target", "body", "handle")[mask.getpixel(tuple(map(round, prediction["pixel_uv"])))]


def same_sensor_point(a,b):
    if a["status"] != b["status"]:
        return False
    if a["status"] == "NO_PICK":
        return True
    return (a["selected_view"] == b["selected_view"] and a["pixel_uv"] == b["pixel_uv"]
            and np.allclose(a["world_xyz_m"], b["world_xyz_m"], atol=1e-9, rtol=0))


def summarize(run, picking):
    baseline = read(BASE_RESULTS)["records"]
    new = read(picking / "records.json")["records"]
    traces = [json.loads(line) for line in (run / "rank_traces.jsonl").read_text().splitlines()]
    rows = samples(3, "val", DATA)
    assert len(baseline) == len(new) == len(traces) == len(rows) == 546
    assert sum(r["success"] for r in baseline) == 525
    by_level = {}
    gains, regressions, anchor_differences, changed_cups = [], [], [], []
    counts = Counter()
    old_fail = Counter()
    new_fail = Counter()
    for old,result,trace,row in zip(baseline,new,traces,rows,strict=True):
        sample = row["sample_id"]
        assert old["sample_id"] == result["sample_id"] == sample
        level = row["level"]
        level_count = by_level.setdefault(level, Counter())
        level_count.update({"requests":1,"baseline_successes":int(old["success"]),"successes":int(result["success"])})
        a,b = old["prediction"],result["prediction"]
        if a.get("candidate_id") and a["candidate_id"] != trace["selected_cup"]:
            changed_cups.append(sample)
        original = trace.get("original", {"status":"NO_PICK"})
        if not same_sensor_point(a, original):
            anchor_differences.append(sample)
        counts["rank_changed"] += trace.get("original_index") != trace.get("chosen_index")
        counts["changed_commands"] += old["conversion"].get("command") != result["conversion"].get("command")
        labeled = scene_folder(row, DATA) / "label" / row["request_id"]
        old_part, new_part = part_for(a, labeled), part_for(b, labeled)
        counts["baseline_target_handle"] += old_part == "handle"
        counts["new_target_handle"] += new_part == "handle"
        if old_part == new_part == "handle":
            counts["both_on_handle"] += 1
            counts["baseline_both_on_handle_success"] += old["success"]
            counts["new_both_on_handle_success"] += result["success"]
        if not old["success"]:
            old_fail[old["outcome"]] += 1
        if not result["success"]:
            new_fail[result["outcome"]] += 1
        if old["success"] != result["success"]:
            field = "gains" if result["success"] else "regressions"
            level_count[field] += 1
            (gains if result["success"] else regressions).append(
                {"sample_id":sample,"level":level,"before":old["outcome"],"after":result["outcome"],
                 "before_part":old_part,"after_part":new_part,
                 "old_prediction":a,"new_prediction":b,"rank_trace":trace})
    success = sum(r["success"] for r in new)
    assert success == 525 + len(gains) - len(regressions)
    summary = {"requests":546,"baseline_successes":525,"successes":success,"success_rate":success/546,
               "by_level":{k:dict(x, gains=x["gains"],regressions=x["regressions"]) for k,x in by_level.items()},
               "counts":dict(counts), "gains":gains,"regressions":regressions,
               "baseline_anchor_differences":anchor_differences,"changed_cups":changed_cups,
               "baseline_failures":dict(old_fail),"failures":dict(new_fail),
               "picking_dir":str(picking.relative_to(ROOT)),
               "val_used_for_fitting":False}
    save(run/"comparison.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("gains","regressions")},indent=2))
    return summary


def notebook(run, summary):
    source = embedded_source()
    trained = read(run / "training.json")
    rank_path = str((run / "contact_ranker.pth").relative_to(ROOT))
    def code(s,tags=None):
        return {"cell_type":"code","metadata":{"tags":tags} if tags else {},
                "execution_count":None,"outputs":[],"source":s}
    def md(s):
        return {"cell_type":"markdown","metadata":{},"source":s}
    first = (f"# CupGraph 집기점 접촉 평가\n\n"
             f"고정 VAL에서 {summary['successes']}/546건({summary['success_rate']:.2%})을 성공했습니다. "
             f"기존 CLIP + GraspCritic은 525/546건입니다. "
             f"TRAIN 후보 {trained['candidate_samples']:,}개로 닫기 직후 양쪽 접촉과 들어 올린 뒤 유지 여부를 학습했습니다.")
    setup = """from pathlib import Path
import json,sys
import torch
here = Path.cwd().resolve()
PROJECT_DIR = next(p for p in (here,*here.parents) if (p/'DATASET_GUIDE.txt').is_file())
sys.path.insert(0,str(PROJECT_DIR))
support = PROJECT_DIR/'experiments/cupgraph_foundation/deps'
if support.is_dir():
    sys.path.insert(0,str(support))
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
"""
    review = f"""from common.catalog import samples
from common.public_io import load_observations
from common.request import parse_request

ranker = PROJECT_DIR / {rank_path!r}
checkpoint = PROJECT_DIR/'weights/cupgraph_clip_top_graspcritic.pth'
dataset = PROJECT_DIR/'dataset'
SAMPLE_ID = 'scene376/request03'
RUN_SAMPLE = False
if RUN_SAMPLE:
    row = next(x for x in samples(3,'val',dataset) if x['sample_id']==SAMPLE_ID)
    model = Predictor(checkpoint,DEVICE,ranker_path=ranker)
    result = model.predict(load_observations(row,dataset),parse_request(row['request']['text']))
    print(json.dumps(result,indent=2))
    print(json.dumps(model.last_rank,indent=2))
"""
    artifact = {"nbformat":4,"nbformat_minor":4,
                "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
                "cells":[md(first),code(setup),md("## 독립 추론"),code(source,["cafe.inference"]),
                         md("## 요청 하나 검토"),code(review)]}
    for cell in artifact["cells"]:
        if cell["cell_type"] == "code":
            compile(cell["source"],"notebook","exec")
    save(run / "experiment.ipynb", artifact)


def evaluate(run, device, workers):
    trained = read(run / "training.json")
    manifest = read(run / "manifest.json")
    assert sha(run/"contact_ranker.pth") == trained["checkpoint_sha256"]
    for path,digest in manifest["weights_sha256"].items():
        assert sha(ROOT/path)==digest
    for path,digest in read(run/"model_sources_sha256.json").items():
        assert sha(ROOT/path)==digest
    local_source = run / "source" / Path(__file__).relative_to(ROOT)
    local_source.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(__file__,local_source)
    save(run/"evaluation_sources_sha256.json",
         {str(Path(__file__).relative_to(ROOT)):sha(local_source),
          str(BASE_RESULTS.relative_to(ROOT)):sha(BASE_RESULTS)})
    model = CachedPredictor(BASELINE,device,ranker_path=run/"contact_ranker.pth")
    if not (run/"verification.json").exists():
        verify(run,device,model)
        print("Offline notebook and single-point output verification passed",flush=True)
    marker = run/"prediction_location.json"
    if marker.exists():
        predictions = Path(read(marker)["prediction_dir"])
    else:
        with (run/"rank_traces.jsonl").open("w",encoding="utf-8") as stream:
            predictions,_ = evaluate_predictions(Trace(model,stream),max_level=3,data_root=DATA,
                views=VIEWS,model_name=EXP.name,output_root=run,checkpoint=BASELINE)
        saved = read(predictions/"predictions.json")
        errors = [r for r in saved["records"] if r.get("outcome") == "model_error"]
        if not saved["complete"] or len(saved["records"]) != 546 or errors:
            raise RuntimeError(f"Incomplete VAL prediction or errors: {errors[:3]}")
        save(marker,{"prediction_dir":str(predictions)})
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    marker = run/"picking_location.json"
    if marker.exists():
        picking = Path(read(marker)["picking_dir"])
    else:
        table = evaluate_saved_picking(predictions,data_root=DATA,robot_workers=workers)
        picking = Path(table.attrs["output"])
        save(marker,{"picking_dir":str(picking)})
    summary = summarize(run,picking)
    notebook(run,summary)
    (EXP/"LATEST_RUN.txt").write_text(str(run.resolve())+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    evaluate(args.run.resolve(),args.device,args.workers)
