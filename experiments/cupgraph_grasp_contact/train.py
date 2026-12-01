"""Extract public RGB-D features and train contact / stable-hold predictors."""

import argparse
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from common.catalog import DATA, samples
from common.public_io import load_observations
from experiments.cupgraph_graspcritic_v2.inference import (
    Predictor as BasePredictor, build_scene, critic_probabilities,
)
from experiments.cupgraph_graspcritic_v2.run import export_estimator
from experiments.cupgraph_grasp_contact.inference import (
    contact_features, handle_batch, observed_clouds,
)
from experiments.cupgraph_grasp_contact.label_train import ARCHIVE, BASELINE, EXP, read, save, sha


def physical_layout(row, plan):
    """TRAIN groups for cross-validation only, separated by collision-world layout."""
    scene = read(ROOT / "robot_world" / "instructor" / row["scene_id"] / "scene.json")
    cups = [(c["xy"], c["yaw"], plan["assets"][str(c["asset_id"])]["files"]["collision"]["sha256"])
            for c in scene["cups"]]
    key = {"robot": scene["robot"], "cups": sorted(cups)}
    return hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def features(run, device):
    from robot.adapter import command_from_prediction

    manifest = read(run / "manifest.json")
    allowed = {r["sample_id"]:r for r in samples(3, "train", DATA)}
    assert len(allowed) == manifest["fixed_train_requests"]
    assert sha(BASELINE) == manifest["weights_sha256"][str(BASELINE.relative_to(ROOT))]
    out = run / "features"
    out.mkdir(exist_ok=True)
    plan = read(ROOT / "robot_world" / "instructor" / "plan.json")
    model = BasePredictor(BASELINE, device=device)
    for i, job in enumerate(manifest["jobs"]):
        name = job["group"] + ".json"
        target = out / name
        if target.exists():
            continue
        path = ARCHIVE / "cases" / name
        assert sha(path) == job["case_sha256"]
        case = read(path)
        row = case["row"]
        assert row == allowed[job["sample_id"]]
        obs = load_observations(row, DATA)
        scene = build_scene(obs, model.config)
        candidates = case["candidates"]
        selected = candidates[0]["prediction"]["candidate_id"]
        cup = next(c for c in scene["cups"] if c["candidate_id"] == selected)
        probabilities, views, boxes = handle_batch(model, obs, scene, cup)
        if probabilities is None:
            raise ValueError(f"TRAIN handle inputs are missing for {job['sample_id']}")
        if i < 2:
            for candidate in candidates:
                expected = command_from_prediction(obs, candidate["prediction"])["command"]
                for field in ("position_world", "quaternion_xyzw", "opening_m", "approach_distance_m"):
                    np.testing.assert_allclose(expected[field], candidate["command"][field], rtol=0, atol=1e-10)
        x = contact_features(candidates, observed_clouds(scene, cup, probabilities, views, boxes), cup)
        base = critic_probabilities([c["features"] for c in candidates], model.critic)
        save(target, {
            "group": job["group"], "layout": physical_layout(row, plan), "case_sha256": job["case_sha256"],
            "geometry": x.tolist(), "base": base.tolist(), "legacy": [c["legacy_score"] for c in candidates],
        })
        if (i+1) % 16 == 0 or i+1 == len(manifest["jobs"]):
            print(f"TRAIN public geometry {i+1}/{len(manifest['jobs'])} groups",flush=True)


def fit(run):
    sys.path.insert(0, str(EXP.parent / "cupgraph_graspcritic_v2/training_deps"))
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.model_selection import GroupKFold

    from experiments.cupgraph_grasp_contact.inference import choose_candidate
    manifest = read(run / "manifest.json")
    cfg = manifest["configuration"]
    library = []
    for job in manifest["jobs"]:
        name = job["group"] + ".json"
        feat = read(run / "features" / name)
        lab = read(run / "labels" / name)
        assert feat["case_sha256"] == lab["case_sha256"] == job["case_sha256"]
        assert len(feat["geometry"]) == len(lab["results"]) == job["candidates"]
        library.append((feat, lab["results"]))
    x = np.concatenate([np.asarray(feat["geometry"], dtype=np.float32) for feat, _ in library])
    hold = np.asarray([row["success"] for _, labels in library for row in labels], dtype=int)
    contact = np.asarray([row["both_fingers"] for _, labels in library for row in labels], dtype=int)
    layout = np.asarray([feat["layout"] for feat, labels in library for _ in labels])
    assert len(x) == len(hold) == len(contact) == len(layout)
    assert len(set(contact)) == len(set(hold)) == 2

    def model_for(indices, labels):
        model = ExtraTreesClassifier(n_estimators=112, max_depth=14, min_samples_leaf=5,
                                     max_features=.8, n_jobs=4, random_state=cfg["seed"])
        model.fit(x[indices], labels[indices])
        return model

    oof = np.zeros((2,len(x)), dtype=np.float32)
    folds = GroupKFold(n_splits=cfg["folds"])
    fold_stats = []
    for index,(train, held) in enumerate(folds.split(x, hold, layout), 1):
        assert not set(layout[train]).intersection(layout[held])
        for task,y in enumerate((hold, contact)):
            oof[task,held] = model_for(train, y).predict_proba(x[held])[:,1]
        fold_stats.append({"fold": index, "examples": len(held), "layouts": len(set(layout[held]))})
    ranges, start = [], 0
    for feat, labels in library:
        end = start + len(labels)
        base = np.asarray(feat["base"], dtype=np.float32)
        legacy = np.asarray(feat["legacy"])
        primary = int((base+1e-5*legacy).argmax())
        ranges.append((base, legacy, hold[start:end], oof[0,start:end], oof[1,start:end], primary))
        start = end

    baseline = sum(int(y[primary]) for _,_,y,_,_,primary in ranges)
    trials = []
    settings = itertools.product((.25,.5,.75,1.), (.25,.5,.65), (.65,.78,.90),
                                 (0.,.01,.025,.045), (-.05,0.,.05))
    for weight, contact_weight, min_hold, margin, min_contact_gain in settings:
        policy = {"enabled":True, "weight":weight, "contact_weight":contact_weight, "min_hold":min_hold,
                  "margin":margin, "min_contact_gain":min_contact_gain}
        gains, losses, changes = 0, 0, 0
        for base,legacy,y,p_hold,p_contact,primary in ranges:
            picked = choose_candidate(base,legacy,p_hold,p_contact,policy)
            gains += int(y[picked] > y[primary])
            losses += int(y[picked] < y[primary])
            changes += int(picked != primary)
        trials.append({"policy":policy,"successes":baseline+gains-losses,"gains":gains,"regressions":losses,
                       "changes":changes})
    # Evaluate an active ranker, with a predeclared minimum number of TRAIN switches.
    selected = max((t for t in trials if t["changes"] >= 5),
                   key=lambda t: (t["successes"],-t["regressions"],-t["changes"]))
    pack = {"schema":"cupgraph_grasp_contact_v1","policy":selected["policy"]}
    for name, labels in (("hold",hold),("contact",contact)):
        model = model_for(np.arange(len(x)),labels)
        pack[name] = export_estimator(model)
        np.testing.assert_allclose(critic_probabilities(x[:512],pack[name]),
                                   model.predict_proba(x[:512])[:,1],atol=1e-6,rtol=0)
    checkpoint = run/"contact_ranker.pth"
    torch.save(pack, checkpoint)
    save(run/"training.json", {
        "trained_on":"train","val_used_for_fit":False,"groups":len(ranges),"layouts":len(set(layout)),
        "candidate_samples":len(x),"stable_positive":int(hold.sum()),"contact_positive":int(contact.sum()),
        "feature_count":x.shape[1],"folds":fold_stats,"baseline_oof_successes":baseline,"selected":selected,
        "calibration_grid":trials,"checkpoint_sha256":sha(checkpoint),
    })
    print("TRAIN policy",selected,"baseline",baseline,"layouts",len(set(layout)),flush=True)


def snapshot(run):
    files = (Path(__file__), EXP/"inference.py", EXP.parent/"cupgraph_graspcritic_v2/inference.py",
             EXP.parent/"cupgraph_clip_graspcritic/inference.py")
    hashes = {}
    for path in files:
        relative = path.relative_to(ROOT)
        target = run/"source"/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,target)
        hashes[str(relative)] = sha(path)
    save(run/"model_sources_sha256.json",hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["features","fit"])
    parser.add_argument("--run",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == "features":
        snapshot(args.run)
        features(args.run,"cuda" if torch.cuda.is_available() else "cpu")
    else:
        fit(args.run)
