"""Learn support for stable lifting from grouped TRAIN robot outcomes."""

import argparse
import itertools
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

import numpy as np
import torch

from experiments.cupgraph_grasp_contact.label_train import read,save,sha
from experiments.cupgraph_grasp_reach.inference import choose
from experiments.cupgraph_graspcritic_v2.inference import critic_probabilities
from experiments.cupgraph_graspcritic_v2.run import export_estimator


def fit(run):
    sys.path.insert(0,str(EXP.parent/"cupgraph_graspcritic_v2/training_deps"))
    from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    manifest=read(run/"manifest.json")
    config=manifest["configuration"]
    all_x,all_y,layouts,groups=[],[],[],[]
    offset=0
    hashes={}
    for job in manifest["jobs"]:
        f=run/"features"/job["filename"]
        data=read(f)
        assert data["sample_id"]==job["sample_id"]
        hashes[f.name]=sha(f)
        labels=np.asarray(data["truth"],dtype=int)
        x=np.asarray(data["x"],dtype=np.float32)
        assert len(labels)==len(x)
        all_x.append(x)
        all_y.append(labels)
        layouts.extend([data["layout"]]*len(x))
        groups.append((True,np.asarray(data["primary"])+offset))
        groups.extend((False,np.asarray(g)+offset) for g in data["secondary"])
        offset+=len(x)
    x=np.concatenate(all_x)
    y=np.concatenate(all_y)
    layouts=np.asarray(layouts)
    splits=list(GroupKFold(n_splits=config["folds"]).split(x,y,layouts))
    for tr,va in splits:
        assert not set(layouts[tr]).intersection(layouts[va])
    methods={
        "extra_trees":lambda:ExtraTreesClassifier(n_estimators=140,max_depth=15,min_samples_leaf=4,
                              max_features=.80,n_jobs=4,random_state=config["seed"]),
        "gradient_boosting":lambda:HistGradientBoostingClassifier(max_iter=170,max_leaf_nodes=15,min_samples_leaf=18,
                              learning_rate=.065,l2_regularization=1.,random_state=config["seed"]),
    }
    baseline=sum(int(y[indices[0]]) for primary,indices in groups if primary)
    trials=[]
    limits=((.30,.45,.58,.70,.82,.92,.98),(.58,.68,.78,.86,.92,.96),(.02,.06,.11,.17,.24))
    for name,make in methods.items():
        out=np.empty(len(y),np.float32)
        for tr,val in splits:
            model=make().fit(x[tr],y[tr])
            out[val]=model.predict_proba(x[val])[:,1]
        prepared=[(primary,out[ids],y[ids]) for primary,ids in groups]
        for high,low,margin in itertools.product(*limits):
            policy={"enabled":True,"max_original":high,"min_replacement":low,"margin":margin}
            stats={k:0 for k in ("gains","regressions","changes","primary_gains","primary_regressions","primary_changes")}
            for is_primary,scores,truth in prepared:
                i=choose(scores,policy)
                values={"gains":int(truth[i]>truth[0]),"regressions":int(truth[i]<truth[0]),"changes":int(i!=0)}
                for k,v in values.items():
                    stats[k]+=v
                    if is_primary:
                        stats["primary_"+k]+=v
            trials.append({"model":name,"policy":policy,**stats})
    safest=[a for a in trials if a["regressions"]==0 and a["changes"]>0]
    if safest:
        best=max(safest,key=lambda a:(a["primary_gains"],a["gains"],-a["primary_changes"],-a["changes"],a["policy"]["margin"]))
    else:
        best={"model":"extra_trees","policy":{"enabled":False},"primary_gains":0,"primary_regressions":0,
              "primary_changes":0,"gains":0,"regressions":0,"changes":0}
    m=methods[best["model"]]().fit(x,y)
    pack=export_estimator(m)
    np.testing.assert_allclose(critic_probabilities(x[:512],pack),m.predict_proba(x[:512])[:,1],atol=1e-6,rtol=0)
    sam=read(EXP.parent/"cupgraph_sam_depth/config.json")
    output=run/"reach_ranker.pth"
    torch.save({"schema":"cupgraph_grasp_reach_v1","hold":pack,"policy":best["policy"],
                "original_alternates":config["original_alternates"],"sam_config":sam,
                "train_base_prior":manifest["train_base_prior"]},output)
    snapshot=run/"source"/Path(__file__).relative_to(ROOT)
    snapshot.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(__file__,snapshot)
    save(run/"training.json",{"train_only":True,"layouts":len(set(layouts)),"samples":len(x),
          "positive_holds":int(y.sum()),"pools":len(groups),"primary_pools":len(manifest["jobs"]),
          "baseline_primary_successes":baseline,"selected":best,"ranker_sha256":sha(output),
          "features_sha256":hashes,"source_sha256":sha(snapshot),"grid":trials})
    print("TRAIN reach ranker",best,"candidates",len(x),"layouts",len(set(layouts)),"primary incumbent",baseline,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    fit(args.run.resolve())
