"""Validate reach-aware ranking with the fixed VAL robot and export a notebook."""

import argparse
import ast
import hashlib
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

import numpy as np
import torch

from common.catalog import DATA,samples
from common.public_io import load_observations
from common.request import parse_request
from common.validation import evaluate_predictions,evaluate_saved_picking
from experiments.cupgraph_clip_graspcritic.activate import standalone
from experiments.cupgraph_grasp_contact.evaluate import Trace,summarize,verify_point
from experiments.cupgraph_grasp_contact.label_train import BASELINE,read,save,sha
from experiments.cupgraph_grasp_reach.inference import Predictor
from experiments.cupgraph_graspcritic_v2.inference import VIEWS


class Cached(Predictor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.key=None
        self.context=None
        self.results={}

    def scene_features(self,obs):
        key=hashlib.blake2b(digest_size=20)
        for view in VIEWS:
            g=obs[view]["geometry"]
            for array in (obs[view]["rgb"],g["depth_m"],g["depth_valid"],g["K"],g["camera_to_world"]):
                array=np.ascontiguousarray(array)
                key.update(repr((array.shape,array.dtype.str)).encode("ascii"))
                key.update(memoryview(array))
        digest=key.digest()
        if digest!=self.key:
            self.context=super().scene_features(obs)
            self.key=digest
            self.results.clear()
        return self.context

    def grasp(self,obs,scene,cup):
        key=cup["candidate_id"]
        if key not in self.results:
            p,d,v=super().grasp(obs,scene,cup)
            self.results[key]=(p.copy(),d,v,self.last_rank)
        p,d,v,self.last_rank=self.results[key]
        return p.copy(),d,v


def pick_defs(text,names):
    parts=[]
    for node in ast.parse(text).body:
        match=getattr(node,"name",None) in names
        match=match or (isinstance(node,ast.Assign) and any(
            isinstance(t,ast.Name) and t.id in names for t in node.targets))
        if match:
            start=min([node.lineno]+[d.lineno for d in getattr(node,"decorator_list",[])])
            parts.append("\n".join(text.splitlines()[start-1:node.end_lineno]))
    assert len(parts)==len(names)
    return "\n\n".join(parts)


def embedded():
    code=standalone().rstrip()+"\n\nClipPredictor = Predictor\nBASELINE = DEFAULT_CHECKPOINT\nimport os\n"
    code+="\n\n"+pick_defs((EXP/"arm_probe.py").read_text(),{"ArmProbe"})
    code+="\n\n"+pick_defs((EXP/"geometry.py").read_text(),{"features_for","jaw_overlap","occupancy"})
    code+="\n\n"+pick_defs((EXP.parent/"cupgraph_grasp_contact/inference.py").read_text(),
                              {"handle_batch","voxel_points","observed_clouds"})
    code+="\n\n"+pick_defs((EXP.parent/"cupgraph_grasp_v4/inference.py").read_text(),{"OFFSETS","nearest_candidates"})
    sam=pick_defs((EXP.parent/"cupgraph_sam_depth/inference.py").read_text(),
                  {"HandleSAM","map_views","eligible_depth","add_proposals"})
    start=sam.index('        dependencies = str(FOUNDATION')
    end=sam.index('        os.environ.setdefault("YOLO_AUTOINSTALL"',start)
    sam=sam[:start]+sam[end:]
    sam=sam.replace('weight = ROOT / config["sam_weight"]','weight = Path(config["sam_weight"])')
    code+="\n\n"+sam
    grasp=pick_defs((EXP/"inference.py").read_text(),{"choose","key_of","baseline_order","merge_candidates","Predictor"})
    grasp=grasp.replace('def __init__(self,checkpoint=None,device="cpu",*,ranker_path=None):',
                        'def __init__(self,checkpoint=None,device="cpu",*,ranker_path=None,sam_path=None):')
    old=('super().__init__(checkpoint,device,policy_path=checkpoint.parent/"cupgraph_clip_top_policy.json",\n'
         '                         grasp_modes=("ungated",))')
    assert grasp.count(old)==1
    grasp=grasp.replace(old,'super().__init__(checkpoint,device)\n        self.sam_path=checkpoint.parent/"mobile_sam.pt" if sam_path is None else Path(sam_path)')
    grasp=grasp.replace('sam_cfg=self.rank["sam_config"]','sam_cfg={**self.rank["sam_config"],"sam_weight":str(self.sam_path)}')
    code+="\n\n"+grasp+"\n"
    compile(code,"cafe.inference","exec")
    return code


def smoke(run,device):
    from experiments.cupgraph_sam_depth.inference import FOUNDATION

    namespace={}
    exec(compile(embedded(),"cafe.inference","exec"),namespace)
    sys.path.insert(0,str(FOUNDATION/"deps"))
    ranker=run/"reach_ranker.pth"

    def deny(*args,**kwargs):
        raise RuntimeError("Inference attempted network access")

    checks=[]
    with patch("socket.socket.connect",deny),patch("socket.create_connection",deny):
        model=Predictor(BASELINE,device,ranker_path=ranker)
        standalone_model=namespace["Predictor"](BASELINE,device,ranker_path=ranker,
                                                sam_path=FOUNDATION/"weights/mobile_sam.pt")
        try:
            for i,row in enumerate(samples(3,"train",DATA)[:2]):
                obs=load_observations(row,DATA)
                request=parse_request(row["request"]["text"])
                if i==1:
                    for p in (model,standalone_model):
                        p.rank["policy"]={**p.rank["policy"],"enabled":True,"max_original":1.,
                                          "min_replacement":.70,"margin":.02}
                a=model.predict(obs,request)
                b=standalone_model.predict(obs,request)
                assert a==b
                assert model.last_rank==standalone_model.last_rank
                verify_point(a,obs)
                checks.append({"sample_id":row["sample_id"],"candidates":model.last_rank.get("candidate_count",0)})
            assert checks[-1]["candidates"]>1 and model.guide is not None
        finally:
            model.close()
            standalone_model.close()
    save(run/"verification.json",{"offline_outputs_match":checks,"measured_3d_point":True})
    print("Reach arm, MobileSAM and standalone notebook verified offline",flush=True)


def export(run,summary):
    setup="""from pathlib import Path
import sys,json
import torch
here=Path.cwd().resolve()
ROOT=next(p for p in (here,*here.parents) if (p/'DATASET_GUIDE.txt').is_file())
sys.path.insert(0,str(ROOT))
deps=ROOT/'experiments/cupgraph_foundation/deps'
if deps.is_dir():
    sys.path.insert(0,str(deps))
device='cuda' if torch.cuda.is_available() else 'cpu'
"""
    ranker=str((run/"reach_ranker.pth").relative_to(ROOT))
    example=f"""from common.catalog import samples
from common.public_io import load_observations
from common.request import parse_request
RUN_SAMPLE=False
if RUN_SAMPLE:
    row=next(r for r in samples(3,'val',ROOT/'dataset') if r['sample_id']=='scene376/request03')
    model=Predictor(ROOT/'weights/cupgraph_clip_top_graspcritic.pth',device,ranker_path=ROOT/{ranker!r},
                    sam_path=ROOT/'experiments/cupgraph_foundation/weights/mobile_sam.pt')
    try:
        print(model.predict(load_observations(row,ROOT/'dataset'),parse_request(row['request']['text'])))
        print(json.dumps(model.last_rank,indent=2))
    finally:
        model.close()
"""
    banner=f"# CupGraph 도달 자세 기반 집기 순위\n\nVAL {summary['successes']}/546건. 기존 최고 모델은 525/546건입니다."
    cells=[{"cell_type":"markdown","source":banner,"metadata":{}}]
    for i,text in enumerate((setup,embedded(),example)):
        cells.append({"cell_type":"code","source":text,"outputs":[],"execution_count":None,
                      "metadata":{"tags":["cafe.inference"]} if i==1 else {}})
    save(run/"experiment.ipynb",{"nbformat":4,"nbformat_minor":4,"cells":cells,
         "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}}})


def evaluate(run,device,workers):
    a=read(run/"manifest.json")
    t=read(run/"training.json")
    assert sha(run/"reach_ranker.pth")==t["ranker_sha256"]
    for n,h in {**a["weights_sha256"],**a["sources_sha256"]}.items():
        assert sha(ROOT/n)==h
    for n,h in t["features_sha256"].items():
        assert sha(run/"features"/n)==h
    snapshot=run/"source"/Path(__file__).relative_to(ROOT)
    snapshot.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(__file__,snapshot)
    if not (run/"verification.json").is_file():
        smoke(run,device)
    marker=run/"prediction_location.json"
    if marker.exists():
        predictions=Path(read(marker)["prediction_dir"])
    else:
        model=Cached(BASELINE,device,ranker_path=run/"reach_ranker.pth")
        try:
            with (run/"rank_traces.jsonl").open("w",encoding="utf-8") as stream:
                predictions,_=evaluate_predictions(Trace(model,stream),max_level=3,data_root=DATA,
                    views=VIEWS,model_name=EXP.name,output_root=run,checkpoint=BASELINE)
        finally:
            model.close()
        saved=read(predictions/"predictions.json")
        failures=[r for r in saved["records"] if r.get("outcome")=="model_error"]
        if not saved["complete"] or len(saved["records"])!=546 or failures:
            raise RuntimeError(f"Incorrect VAL prediction list: {failures[:3]}")
        save(marker,{"prediction_dir":str(predictions)})
    marker=run/"picking_location.json"
    if marker.exists():
        picking=Path(read(marker)["picking_dir"])
    else:
        table=evaluate_saved_picking(predictions,data_root=DATA,robot_workers=workers)
        picking=Path(table.attrs["output"])
        save(marker,{"picking_dir":str(picking)})
    summary=summarize(run,picking)
    traces=[line for line in (run/"rank_traces.jsonl").read_text().splitlines() if line.strip()]
    assert len(traces)==546
    import json
    rows=[json.loads(line) for line in traces]
    summary["extra_statistics"]={"sam_points_selected":sum(r.get("selected_sam",False) for r in rows)}
    summary["eligible_for_activation"]=bool(summary["gains"] and not summary["regressions"]
        and not summary["changed_cups"] and not summary["baseline_anchor_differences"])
    save(run/"comparison.json",summary)
    export(run,summary)
    (EXP/"LATEST_RUN.txt").write_text(str(run)+"\n",encoding="utf-8")
    print("Reach acceptance",summary["eligible_for_activation"],summary["extra_statistics"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers",type=int,default=12)
    x=p.parse_args()
    torch.set_num_threads(4)
    evaluate(x.run.resolve(),x.device,x.workers)
