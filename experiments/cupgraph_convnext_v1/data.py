"""Training/analysis data access. This module is never included in inference cells."""
from collections import OrderedDict
import json
from pathlib import Path
import numpy as np
from PIL import Image
from inference import VIEWS, build_scene, refine_circle


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(project, split):
    if split not in ("train", "val"):
        raise ValueError("Only the fixed TRAIN and VAL lists are supported")
    rows = []
    for level in (1, 2, 3):
        rows.extend(read_json(Path(project)/"dataset"/f"L{level}.json")["splits"][split])
    expected = {"train": 1050, "val": 546}[split]
    if len(rows) != expected or len({r["sample_id"] for r in rows}) != expected:
        raise ValueError("The fixed dataset lists changed")
    if any(r["split"] != split for r in rows):
        raise ValueError("Split metadata differs")
    return sorted(rows, key=lambda r: r["sample_id"])


def load_public_observations(folder):
    folder = Path(folder)
    cameras = read_json(folder/"camera.json")
    result = {}
    for view in VIEWS:
        with Image.open(folder/"rgb"/(view+".png")) as image:
            rgb = np.array(image.convert("RGB"))
        with Image.open(folder/"depth"/(view+".tiff")) as image:
            depth = np.array(image, dtype=np.float32)
        with Image.open(folder/"depth"/(view+"_valid.png")) as image:
            valid = np.array(image) > 0
        result[view] = {"rgb": rgb, "geometry": {"depth_m": depth, "depth_valid": valid,
            "K": np.asarray(cameras[view]["K"], np.float64),
            "camera_to_world": np.asarray(cameras[view]["camera_to_world"], np.float64)}}
    return result


class SceneCache:
    def __init__(self, project, config, size=4):
        self.project, self.config, self.size = Path(project), config, size
        self.cache = OrderedDict()

    def get(self, row):
        key = row["scene_path"]  # Loader bookkeeping only; never passed as a model feature.
        if key not in self.cache:
            observations = load_public_observations(self.project/"dataset"/key)
            self.cache[key] = observations, build_scene(observations, self.config)
            if len(self.cache) > self.size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]


def read_labels(project, row):
    folder = Path(project)/"dataset"/row["scene_path"]/"label"/row["request_id"]
    points = read_json(folder/"points.json")
    parts = {}
    for view in VIEWS:
        with Image.open(folder/points[view]["target_parts"]) as image:
            parts[view] = np.array(image)
    return parts, points


def annotated_center(scene, parts):
    """Center estimated from GT body masks and public depth, for audit/matching only."""
    cloud = []
    for view in VIEWS:
        xyz, valid = scene["rasters"][view]
        keep = (parts[view] == 1) & valid & (xyz[..., 2] > .03) & (xyz[..., 2] < .115)
        cloud.append(xyz[keep, :2])
    xy = np.concatenate(cloud, 0).astype(np.float64)
    if len(xy) < 30:
        return None
    if len(xy) > 5000:
        xy = xy[np.linspace(0, len(xy)-1, 5000, dtype=int)]
    origin = xy.mean(0)
    q = xy-origin
    solution, _, _, _ = np.linalg.lstsq(np.c_[2*q, np.ones(len(q))], (q*q).sum(1), rcond=None)
    center = solution[:2]+origin
    radius = float(np.sqrt(max(solution[2]+(solution[:2]**2).sum(), 1e-12)))
    center, radius = refine_circle(xy, center, radius, .004)
    return {"center_xy_m": center.tolist(), "radius_m": float(radius), "body_points": len(xy)}


def match_target(scene, parts, max_error=.025):
    truth = annotated_center(scene, parts)
    if truth is None or not scene["cups"]:
        return None, truth, None
    distances = [float(np.linalg.norm(np.asarray(cup["center_xy_m"])-truth["center_xy_m"])) for cup in scene["cups"]]
    index = int(np.argmin(distances))
    return (scene["cups"][index] if distances[index] <= max_error else None), truth, distances[index]


def audit_geometry(project, config, rows, event=None):
    cache = SceneCache(project, config)
    details = []
    for i, row in enumerate(rows, 1):
        observations, scene = cache.get(row)
        parts, points = read_labels(project, row)
        cup, truth, error = match_target(scene, parts)
        details.append({"sample_id": row["sample_id"], "level": row["level"], "split": row["split"],
                        "detected_candidates": len(scene["cups"]), "target_matched": cup is not None,
                        "nearest_center_error_m": error, "annotated_center": truth,
                        "matched_candidate": cup})
        if event and (i % 25 == 0 or i == len(rows)):
            event("geometry_audit", {"done": i, "total": len(rows), "matched": sum(d["target_matched"] for d in details)})
    summary = {}
    for level in ("L1", "L2", "L3", "ALL"):
        group = [d for d in details if level == "ALL" or d["level"] == level]
        if not group:
            continue
        errors = [d["nearest_center_error_m"] for d in group if d["nearest_center_error_m"] is not None]
        summary[level] = {"requests": len(group), "matched": sum(d["target_matched"] for d in group),
                          "recall_at_25mm": sum(d["target_matched"] for d in group)/len(group),
                          "median_center_error_m": float(np.median(errors)) if errors else None,
                          "mean_linked_views": float(np.mean([sum(v["present"] for v in d["matched_candidate"]["views"].values())
                            for d in group if d["target_matched"]])) if any(d["target_matched"] for d in group) else None}
    return {"summary": summary, "details": details,
            "gt_usage": "GT masks only establish audit correspondences; public-only build_scene receives no labels"}
