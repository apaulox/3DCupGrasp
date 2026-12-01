"""Stage, verify and activate the strictly better reach-aware model."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

import torch

from common.catalog import DATA,samples
from common.public_io import load_observations
from common.request import parse_request
from experiments.cupgraph_grasp_contact.label_train import BASELINE,read,save,sha
from experiments.cupgraph_grasp_reach.evaluate import embedded
from experiments.cupgraph_sam_depth.inference import FOUNDATION
from robot.adapter import command_from_prediction

RANKER="weights/reach_ranker.pth"
SAM="weights/mobile_sam.pt"
CHECKPOINT=str(BASELINE.relative_to(ROOT))
REGISTRY="experiments/registry.json"


def stage_package(run,summary):
    package=run/"submission_ready"
    package.mkdir(exist_ok=True)
    (package/"weights").mkdir(exist_ok=True)
    nb=read(ROOT/"improved.ipynb")
    code_cell=next(c for c in nb["cells"] if "cafe.inference" in c.get("metadata",{}).get("tags",[]))
    code_cell.update(source=embedded(),execution_count=None,outputs=[])
    nb["cells"][0]["source"]=("# Cafe Robot — CupGraph + CLIP + 도달 자세 기반 집기 순위\n\n"
         "네 시점 RGB-D에서 같은 컵을 연결한 뒤 ConvNeXt와 CLIP으로 목표 컵을 고릅니다. "
         "HandleNet, 주변 실측 픽셀과 MobileSAM으로 만든 후보를 실제로 도달할 그리퍼 자세와 "
         "TRAIN 로봇 집기 결과로 평가합니다. 최종 출력은 원본 픽셀의 Depth로 얻은 3D 집기점 한 개입니다. "
         f"고정 VAL에서 {summary['successes']}/546건({summary['success_rate']:.2%})을 성공했습니다.")
    nb["cells"][6].update(source="""from common.catalog import samples
from common.public_io import load_observations
SAMPLE_ID = "scene376/request03"
row = next(r for r in samples(MAX_LEVEL, "val", DATA_DIR) if r["sample_id"] == SAMPLE_ID)
obs = load_observations(row, DATA_DIR)
request = {k: row["request"][k] for k in ("text", "color", "pattern")}
predictor = Predictor(checkpoint=CHECKPOINT_PATH, device=DEVICE)
try:
    print(json.dumps(predictor.predict(obs, request), indent=2))
    print(json.dumps(predictor.last_rank, indent=2))
finally:
    predictor.close()
""",execution_count=None,outputs=[])
    nb['cells'][8].update(source='from common.validation import evaluate_predictions, evaluate_saved_picking\nif RUN_PREDICTION_EVALUATION:\n    evaluation_model = Predictor(checkpoint=CHECKPOINT_PATH, device=DEVICE)\n    try:\n        PREDICTIONS_DIR, prediction_table = evaluate_predictions(\n            evaluation_model, max_level=MAX_LEVEL, data_root=DATA_DIR, views=VIEWS,\n            model_name="cupgraph_grasp_reach", output_root=PROJECT_DIR / "runs",\n            checkpoint=CHECKPOINT_PATH,\n        )\n    finally:\n        evaluation_model.close()\n    display(prediction_table)\nif RUN_ROBOT_EVALUATION:\n    if PREDICTIONS_DIR is None:\n        raise ValueError("Enable prediction evaluation or provide a saved prediction folder.")\n    display(evaluate_saved_picking(PREDICTIONS_DIR, data_root=DATA_DIR, robot_workers=8))\n',execution_count=None,outputs=[])
    table=["## 5. 저장된 측정 결과","","| 구간 | 성공 / 요청 |","|---|---:|"]
    table.extend(f"| {k} | {v['successes']} / {v['requests']} |" for k,v in summary["by_level"].items())
    table.append(f"| 전체 | {summary['successes']} / {summary['requests']} |")
    nb["cells"][9]["source"]="\n".join(table)+"\n"
    for cell in nb["cells"]:
        if cell["cell_type"]=="code":
            compile(cell["source"],"improved.ipynb","exec")
    save(package/"improved.ipynb",nb)
    shutil.copy2(ROOT/"baseline.ipynb",package/"baseline.ipynb")
    shutil.copy2(ROOT/"submission.json",package/"submission.json")
    req=(ROOT/"requirements.txt").read_text().rstrip()
    (package/"requirements.txt").write_text(req+
           "\n\nultralytics==8.3.230\nopencv-python==4.11.0.86\n",encoding="utf-8")
    fixed=["weights/baseline.pth",CHECKPOINT,"weights/cupgraph_clip_top_policy.json",
           "weights/cupgraph_clip_vit_b32.pt"]
    for name in fixed:
        if not (package/name).is_file():
            os.link(ROOT/name,package/name)
    shutil.copy2(run/"reach_ranker.pth",package/RANKER)
    shutil.copy2(FOUNDATION/"weights/mobile_sam.pt",package/SAM)
    return package


def check_package(package,run,summary):
    nb=read(package/"improved.ipynb")
    src=next(c["source"] for c in nb["cells"] if "cafe.inference" in c.get("metadata",{}).get("tags",[]))
    ns={}
    exec(compile(src,"improved.ipynb:cafe.inference","exec"),ns)
    expected={r["sample_id"]:r for r in read(ROOT/summary["picking_dir"]/"records.json")["records"]}
    rows={r["sample_id"]:r for r in samples(3,"val",DATA)}
    ids=[x["sample_id"] for x in summary["gains"]]
    ids.extend(next(r["sample_id"] for r in rows.values() if r["level"]==level
                    and expected[r["sample_id"]]["success"] and r["sample_id"] not in ids)
               for level in ("L1","L2","L3"))
    observations={i:load_observations(rows[i],DATA) for i in ids}
    device="cuda" if torch.cuda.is_available() else "cpu"
    sys.path.insert(0,str(FOUNDATION/"deps"))

    def deny(*args,**kwargs):
        raise RuntimeError("Submission attempted network access")

    previous=Path.cwd()
    try:
        os.chdir(package)
        with patch("socket.socket.connect",deny),patch("socket.create_connection",deny):
            cfg=read(Path("submission.json"))
            model=ns["Predictor"](cfg["improved_checkpoint"],device=device)
            try:
                for sample in ids:
                    obs=observations[sample]
                    result=model.predict(obs,parse_request(rows[sample]["request"]["text"]))
                    assert result==expected[sample]["prediction"],sample
                    actual=json.loads(json.dumps(command_from_prediction(obs,result)))
                    assert actual==expected[sample]["conversion"],sample
            finally:
                model.close()
    finally:
        os.chdir(previous)
    return ids


def activate(run):
    summary=read(run/"comparison.json")
    registry=read(ROOT/REGISTRY)
    assert registry["active_experiment"]=="cupgraph_clip_graspcritic"
    assert summary["eligible_for_activation"] and summary["requests"]==546 and summary["successes"]==530
    assert len(summary["gains"])==5 and not summary["regressions"] and not summary["changed_cups"]
    package=stage_package(run,summary)
    verified=check_package(package,run,summary)
    targets=("improved.ipynb","requirements.txt",RANKER,SAM)
    prior_targets=("improved.ipynb","requirements.txt","submission.json",REGISTRY,RANKER,SAM)
    backup=ROOT/"backups"/datetime.now().strftime("before_grasp_reach_%Y%m%d_%H%M%S_%f")
    backup.mkdir(parents=True)
    existed=[]
    for name in prior_targets:
        p=ROOT/name
        if p.is_file():
            target=backup/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,target)
            existed.append(name)
    backup_hashes={name:sha(backup/name) for name in existed}
    save(backup/"manifest.json",{"previous_active":registry["active_experiment"],"sha256":backup_hashes})
    try:
        for name in targets:
            target=ROOT/name
            temp=target.with_suffix(target.suffix+".reach-tmp")
            shutil.copy2(package/name,temp)
            temp.replace(target)
            assert sha(target)==sha(package/name)
        relative=str(run.relative_to(ROOT))
        old=registry["experiments"][registry["active_experiment"]]
        old["promoted_to_default"]=False
        registry["active_experiment"]=EXP.name
        registry["experiments"][EXP.name]={"directory":str(EXP.relative_to(ROOT)),"entrypoint":"evaluate.py",
              "role":"Panda reach and observed grasp surfaces score stable lift proposals",
              "latest_run":relative,"notebook":relative+"/experiment.ipynb","checkpoint":CHECKPOINT,
              "reach_ranker":RANKER,"sam_weights":SAM,"submission_notebook":"improved.ipynb",
              "submission_checkpoint":CHECKPOINT,"status":"robot_evaluated","promoted_to_default":True,
              "successes":summary["successes"],"active_successes":summary["successes"],"requests":546,
              "gains":5,"regressions":0,"rollback_checkpoint":str(backup),
              "evaluation":relative+"/comparison.json"}
        save(ROOT/REGISTRY,registry)
        installed={name:sha(ROOT/name) for name in targets}
        save(run/"activation.json",{"active":EXP.name,"paired_successes":530,"requests":546,"gains":5,
                  "regressions":0,"saved_prior":str(backup),"isolated_offline_requests":verified,
                  "submission_ready":str(package),"sha256":installed})
    except BaseException:
        for name in (*targets,REGISTRY):
            if name in existed:
                shutil.copy2(backup/name,ROOT/name)
            elif name in targets:
                (ROOT/name).unlink(missing_ok=True)
        raise
    print("Active",EXP.name,"verified requests",verified,"backup",backup,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    activate(args.run.resolve())
