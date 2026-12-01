"""Replay archived TRAIN pixel candidates through the current fixed controller."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
ARCHIVE = ROOT / "experiments/cupgraph_graspcritic_v2/runs/20261129_134037_380306"
BASELINE = ROOT / "weights/cupgraph_clip_top_graspcritic.pth"
CLIP_WEIGHTS = ROOT / "experiments/cupgraph_foundation/weights/ViT-B-32.pt"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare():
    from importlib.metadata import version
    from common.catalog import DATA, samples, dataset_index_hashes

    run = EXP / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    (run / "labels").mkdir()
    source = run / "source"
    source.mkdir()
    tracked = [EXP / "config.json", Path(__file__),
               ROOT / "robot/backend/cv_stable_executor.py", ROOT / "robot/backend/cafe_robot.py",
               ROOT / "robot/backend/open_lift.py", ROOT / "robot/backend/open_lift_metric.py",
               ROOT / "robot/executor.py", ROOT / "robot/adapter.py"]
    for path in tracked:
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cfg = read(EXP / "config.json")
    allowed = {r["sample_id"] for r in samples(3, "train", DATA)}
    assert len(allowed) == 1050
    archive_index = ARCHIVE / "dataset_indexes_sha256.json"
    assert all(sha(DATA / name) == digest for name, digest in read(archive_index).items())
    pools = {"mixed": [], "all_success": [], "all_failure": []}
    for path in sorted((ARCHIVE / "rollouts").glob("*.json")):
        archive = read(path)
        assert archive["complete"] and archive["labels_split"] == "train"
        assert archive["sample_id"] in allowed
        labels = [x["success"] for x in archive["results"]]
        bucket = "all_success" if all(labels) else ("mixed" if any(labels) else "all_failure")
        case_path = ARCHIVE / "cases" / path.name
        assert sha(case_path) == archive["case_sha256"]
        pools[bucket].append({"group": path.stem, "sample_id": archive["sample_id"],
                              "candidates": len(labels), "case_sha256": archive["case_sha256"],
                              "archive_rollout_sha256": sha(path), "stratum": bucket})
    rng = random.Random(cfg["seed"])
    jobs = sum((rng.sample(items, min(len(items), cfg[f"train_{bucket}_groups"]))
                for bucket, items in pools.items()), [])
    jobs.sort(key=lambda item: item["group"])
    save(run / "manifest.json", {
        "experiment": EXP.name, "configuration": cfg, "label_split": "train",
        "val_used_for_fitting": False, "fixed_train_requests": len(allowed),
        "train_dataset_indexes_sha256": dataset_index_hashes(3, "train", DATA),
        "val_dataset_indexes_sha256": dataset_index_hashes(3, "val", DATA),
        "archive": str(ARCHIVE.relative_to(ROOT)), "jobs": jobs,
        "strata": {k: len(v) for k, v in pools.items()},
        "weights_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                           (BASELINE, CLIP_WEIGHTS, BASELINE.parent / "cupgraph_clip_top_policy.json")},
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in tracked},
        "packages": {name: version(name) for name in ("torch", "numpy", "pybullet", "Pillow")}, 
        "fixed_profile": "safe_transit_smooth_lift", "closure_tick": 630,
    })
    print("RUN", run, "TRAIN groups", len(jobs), "candidate executions", sum(j["candidates"] for j in jobs), flush=True)
    return run


def label_one(job, run):
    from robot.executor import PlainRobotScene
    from robot.backend.open_lift import GraspPose

    class ContactScene(PlainRobotScene):
        def _advance(self, ticks):
            super()._advance(ticks)
            if self.tick == 630:
                contacts = self.p.getContactPoints(bodyA=self.cup, bodyB=self.robot, physicsClientId=self.client)
                self.closed_fingers = sorted({c[4] for c in contacts if c[9] > .01} & {9, 10})

    case_path = ARCHIVE / "cases" / (job["group"] + ".json")
    assert sha(case_path) == job["case_sha256"]
    case = read(case_path)
    row = case["row"]
    assert row["split"] == "train" and row["sample_id"] == job["sample_id"]
    assert len(case["candidates"]) == job["candidates"]
    scene = read(ROOT / "robot_world" / "instructor" / row["scene_id"] / "scene.json")
    matches = [cup for cup in scene["cups"] if (cup["body_color"], cup["pattern"]) ==
               (row["request"]["color"], row["request"]["pattern"])]
    if len(matches) != 1:
        raise ValueError(f"TRAIN request {row['sample_id']} must identify one cup")
    results = []
    for candidate in case["candidates"]:
        with ContactScene(ROOT / "robot_world", row["scene_id"], matches[0]["color"], record=False) as env:
            assert [env.p.getJointInfo(env.robot, i, physicsClientId=env.client)[12]
                    for i in (9, 10)] == [b"panda_leftfinger", b"panda_rightfinger"]
            metric = env.execute_grasp(GraspPose(**candidate["command"]))
            fingers = env.closed_fingers
            results.append({
                "closure_fingers": fingers, "both_fingers": len(fingers) == 2,
                "terminal_hold_seconds": metric["terminal_hold_seconds"],
                "success": metric["success"], "max_rise_m": metric["max_rise_m"],
                "other_cup_lifted": any(v >= .10 for v in env.other_cup_rises().values()),
                "tracking_error_m": env.motion_phases[2]["tracking_error_m"],
            })
    save(run / "labels" / case_path.name, {"case_sha256": job["case_sha256"], "results": results})
    return len(results), sum(r["both_fingers"] for r in results), sum(r["success"] for r in results)


def collect(run, workers):
    manifest = read(run / "manifest.json")
    assert manifest["label_split"] == "train"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    jobs = [job for job in manifest["jobs"] if not (run / "labels" / (job["group"] + ".json")).is_file()]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = [pool.submit(label_one, job, run) for job in jobs]
        for index, f in enumerate(as_completed(pending), 1):
            f.result()
            if index % 8 == 0 or index == len(jobs):
                print(f"TRAIN contact labels {index}/{len(jobs)} groups", flush=True)
    totals = Counter()
    for job in manifest["jobs"]:
        item = read(run / "labels" / (job["group"] + ".json"))
        assert item["case_sha256"] == job["case_sha256"] and len(item["results"]) == job["candidates"]
        totals["episodes"] += len(item["results"])
        totals.update({k: sum(r[k] for r in item["results"]) for k in ("success", "both_fingers", "other_cup_lifted")})
    save(run / "labels_summary.json", {"groups": len(manifest["jobs"]), **totals})
    print("TRAIN labels", dict(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    run = args.run.resolve() if args.run else prepare()
    collect(run, args.workers or read(run / "manifest.json")["configuration"]["workers"])
