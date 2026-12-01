"""Build perceived arm features for existing TRAIN physical candidate outcomes."""

import argparse
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

from experiments.cupgraph_grasp_contact.label_train import ARCHIVE,BASELINE,CLIP_WEIGHTS,read,save,sha

SAM=ROOT/"experiments/cupgraph_sam_depth/runs/20261130_212809_953773"
V4=ROOT/"experiments/cupgraph_grasp_v4/runs/20261201_124044_684828"
PROBE=None


def init(base):
    from experiments.cupgraph_grasp_reach.arm_probe import ArmProbe
    global PROBE
    PROBE=ArmProbe(base)


def pool_features(candidates,clouds,output,known):
    from experiments.cupgraph_grasp_reach.geometry import features_for
    x=[features_for(candidate,clouds,PROBE).tolist() for candidate in candidates]
    save(output,{**known,"x":x})
    return len(x)


def prepare():
    import numpy as np
    from common.catalog import DATA,dataset_index_hashes,samples
    from experiments.cupgraph_sam_depth.inference import FOUNDATION

    train=samples(3,"train",DATA)
    allowed={r["sample_id"] for r in train}
    assert len(allowed)==1050
    scene_dir=ROOT/"robot_world/instructor"
    scenes=sorted({r["scene_id"] for r in train})
    # Estimate a single base from TRAIN robot telemetry, like any learned parameter.
    bases=[read(scene_dir/scene/"scene.json")["robot"]["base_world_m"] for scene in scenes]
    prior=np.median(bases,axis=0).tolist()
    assert all(sha(DATA/name)==hash_value for name,hash_value in read(ARCHIVE/"dataset_indexes_sha256.json").items())
    assert all(r["split"]=="train" for r in train)
    config=read(EXP/"config.json")
    union={x.name for x in (SAM/"train_cases").glob("*.json")} | {x.name for x in (V4/"labels").glob("*.json")}
    jobs=[]
    for name in sorted(union):
        arch=ARCHIVE/"cases"/name
        a=read(ARCHIVE/"rollouts"/name)
        assert a["sample_id"] in allowed and a["labels_split"]=="train" and a["complete"]
        assert a["case_sha256"]==sha(arch)
        input_paths=[arch,ARCHIVE/"rollouts"/name]
        paths={"case":str(arch.relative_to(ROOT)),"labels":str((ARCHIVE/"rollouts"/name).relative_to(ROOT))}
        for tag,maybe in (("sam",SAM/"train_cases"/name),("v4",V4/"cases"/name),("v4_labels",V4/"labels"/name)):
            if maybe.is_file():
                input_paths.append(maybe)
                paths[tag]=str(maybe.relative_to(ROOT))
        jobs.append({"filename":name,"sample_id":a["sample_id"],"paths":paths,
                     "hashes":{str(p.relative_to(ROOT)):sha(p) for p in input_paths}})
    run=EXP/"runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    (run/"features").mkdir(parents=True)
    sources=[EXP/"config.json",EXP/"arm_probe.py",EXP/"geometry.py",EXP/"inference.py",Path(__file__)]
    for name in ("cupgraph_grasp_contact/inference.py","cupgraph_grasp_v4/inference.py",
                 "cupgraph_graspcritic_v2/inference.py","cupgraph_sam_depth/inference.py",
                 "cupgraph_clip_graspcritic/inference.py"):
        sources.append(EXP.parent/name)
    for name in ("adapter.py","executor.py","backend/open_lift.py","backend/cv_stable_executor.py",
                 "backend/cafe_attribute_robot.py","backend/cafe_robot.py"):
        sources.append(ROOT/"robot"/name)
    for p in sources:
        target=run/"source"/p.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
    files=[BASELINE,CLIP_WEIGHTS,BASELINE.parent/"cupgraph_clip_top_policy.json",FOUNDATION/"weights/mobile_sam.pt"]
    save(run/"manifest.json",{"experiment":EXP.name,"configuration":config,
         "train_base_prior":prior,"train_base_scene_count":len(scenes),
         "train_base_frequency":[[list(k),n] for k,n in Counter(map(tuple,bases)).items()],
         "train_dataset_indexes_sha256":dataset_index_hashes(3,"train",DATA),
         "val_dataset_indexes_sha256":dataset_index_hashes(3,"val",DATA),
         "jobs":jobs,"val_used_for_fitting":False,
         "weights_sha256":{str(p.relative_to(ROOT)):sha(p) for p in files},
         "sources_sha256":{str(p.relative_to(ROOT)):sha(p) for p in sources},
         "environment":{k:version(k) for k in ("torch","numpy","pybullet","Pillow")}})
    print("RUN",run,"TRAIN geometric cases",len(jobs),flush=True)
    return run


def collect(run,workers):
    import numpy as np
    import torch
    from common.catalog import DATA,samples
    from common.public_io import load_observations
    from experiments.cupgraph_grasp_contact.inference import handle_batch,observed_clouds
    from experiments.cupgraph_grasp_contact.train import physical_layout
    from experiments.cupgraph_graspcritic_v2.inference import Predictor,build_scene,_sensor_cloud,candidate_command
    from experiments.cupgraph_grasp_reach.inference import baseline_order,key_of

    manifest=read(run/"manifest.json")
    for path,digest in {**manifest["weights_sha256"],**manifest["sources_sha256"]}.items():
        assert sha(ROOT/path)==digest
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    torch.set_num_threads(4)
    model=Predictor(BASELINE,"cuda" if torch.cuda.is_available() else "cpu")
    plan=read(ROOT/"robot_world/instructor/plan.json")
    allowed={r["sample_id"]:r for r in samples(3,"train",DATA)}
    pending=deque()
    completed,total=0,0

    def flush():
        nonlocal completed,total
        total+=pending.popleft().result()
        completed+=1
        if completed%20==0 or completed==len(manifest["jobs"]):
            print("TRAIN reach features",completed,len(manifest["jobs"]),"candidates",total,flush=True)

    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=init,initargs=(manifest["train_base_prior"],)) as pool:
        for job in manifest["jobs"]:
            dest=run/"features"/job["filename"]
            if dest.is_file():
                completed+=1
                total+=len(read(dest)["x"])
                continue
            paths={k:ROOT/v for k,v in job["paths"].items()}
            for p,digest in job["hashes"].items():
                assert sha(ROOT/p)==digest
            case=read(paths["case"])
            row=case["row"]
            assert row==allowed[job["sample_id"]]
            obs=load_observations(row,DATA)
            scene=build_scene(obs,model.config)
            existing=case["candidates"]
            cup=next(c for c in scene["cups"] if c["candidate_id"]==existing[0]["prediction"]["candidate_id"])
            with torch.inference_mode():
                probs,views,boxes=handle_batch(model,obs,scene,cup)
                clouds=observed_clouds(scene,cup,probs,views,boxes)
            cands,truth,names,index=[],[],[],{}
            labels=read(paths["labels"])["results"]

            def add(c,label,origin):
                key=key_of(c)
                if key in index:
                    assert truth[index[key]]==bool(label),(row["sample_id"],key)
                    return index[key]
                idx=len(cands)
                index[key]=idx
                cands.append(c)
                truth.append(bool(label))
                names.append(origin)
                return idx

            for c,l in zip(existing,labels,strict=True):
                add(c,l["success"],"original")
            order=baseline_order(existing,model.critic)
            primary=[int(i) for i in order[:1+manifest["configuration"]["original_alternates"]]]
            anchors=[]
            for p in ("v4","sam"):
                if p not in paths:
                    continue
                source=read(paths[p])
                if p=="v4":
                    results=read(paths["v4_labels"])
                    assert results["case_sha256"]==sha(paths["v4"])
                    for g,t in zip(source["pools"],results["results"],strict=True):
                        group=[add(c,l["hold"],"micro") for c,l in zip(g["candidates"],t,strict=True)]
                        if g["primary"]:
                            assert group[0]==primary[0]
                            primary.extend(group[1:])
                        else:
                            anchors.append(group)
                else:
                    assert source["source_case_sha256"]==sha(paths["case"])
                    local_cloud={}
                    for pred,result in zip(source["extra_predictions"],source["extra_outcomes"],strict=True):
                        view=pred["selected_view"]
                        if view not in local_cloud:
                            local_cloud[view]=_sensor_cloud(obs[view])
                        cmd,_=candidate_command(obs[view],pred["pixel_uv"],pred["world_xyz_m"],local_cloud[view])
                        primary.append(add({"command":cmd,"prediction":pred,"sam_proposal":True},result["success"],"sam"))
            primary=list(dict.fromkeys(primary))
            anchors=[list(dict.fromkeys(a)) for a in anchors]
            info={"sample_id":row["sample_id"],"layout":physical_layout(row,plan),
                  "truth":truth,"source_counts":dict(Counter(names)),"primary":primary,"secondary":anchors}
            pending.append(pool.submit(pool_features,cands,clouds,dest,info))
            if len(pending)>=workers*2:
                flush()
        while pending:
            flush()
    save(run/"collection.json",{"groups":completed,"candidates":total})
    print("TRAIN reach collection finished",completed,total,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int)
    parser.add_argument("--run",type=Path)
    args=parser.parse_args()
    run=args.run.resolve() if args.run else prepare()
    collect(run,args.workers or read(run/"manifest.json")["configuration"]["workers"])
