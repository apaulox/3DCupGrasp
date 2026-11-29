"""Common fixed-VAL evaluation with public-input stage traces and post-hoc diagnostics."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from inference import Predictor, VIEWS, world_raster
from data import read_rows, load_public_observations, read_labels, annotated_center


class TracedPredictor:
    def __init__(self, predictor, path):
        self.predictor, self.path, self.count = predictor, path, 0

    def predict(self, observations, request):
        self.count += 1
        try:
            prediction = self.predictor.predict(observations, request)
            entry = {"prediction_index": self.count-1, "request": request,
                     "prediction": prediction, "debug": self.predictor.last_debug}
        except Exception as error:
            entry = {"prediction_index": self.count-1, "request": request,
                     "error": f"{type(error).__name__}: {error}"}
            with self.path.open("a") as stream: stream.write(json.dumps(entry, allow_nan=False)+"\n")
            raise
        with self.path.open("a") as stream: stream.write(json.dumps(entry, allow_nan=False)+"\n")
        return prediction


def stage_diagnostics(project, prediction_dir, trace_path, run):
    records = json.loads((prediction_dir/"predictions.json").read_text())["records"]
    traces = [json.loads(line) for line in trace_path.read_text().splitlines()]
    rows = {r["sample_id"]: r for r in read_rows(project, "val")}
    assert len(records) == len(traces) == 546
    details = []
    for index, (record, trace) in enumerate(zip(records, traces), 1):
        row = rows[record["sample_id"]]
        observations = load_public_observations(project/"dataset"/row["scene_path"])
        parts, annotations = read_labels(project, row)
        scene = {"rasters": {v: world_raster(observations[v]) for v in VIEWS}}
        truth = annotated_center(scene, parts)
        debug = trace.get("debug", {})
        candidates = debug.get("candidates", [])
        distance = [float(np.linalg.norm(np.asarray(c["center_xy_m"])-truth["center_xy_m"])) for c in candidates] if truth else []
        target_detected = bool(distance and min(distance) <= .025)
        selected = next((c for c in candidates if c["candidate_id"] == debug.get("selected_candidate")), None)
        selected_correct = bool(selected and truth and np.linalg.norm(np.asarray(selected["center_xy_m"])-truth["center_xy_m"]) <= .025)
        part = None
        prediction = record.get("prediction", {})
        if prediction.get("status") == "PICK":
            u, v = np.rint(prediction["pixel_uv"]).astype(int)
            part = int(parts[prediction["selected_view"]][v, u])
        details.append({"sample_id": row["sample_id"], "level": row["level"], "target_candidate_detected": target_detected,
                        "selected_candidate_is_target": selected_correct, "predicted_pixel_part": part,
                        "status": prediction.get("status", "model_error"), "error": record.get("error")})
        if index % 100 == 0: run.event("posthoc_stage_audit", {"done": index, "total": len(records)})
    summary = {}
    for level in ("L1", "L2", "L3", "ALL"):
        group = [d for d in details if level == "ALL" or d["level"] == level]
        summary[level] = {"requests": len(group), "target_candidate_detected": sum(d["target_candidate_detected"] for d in group),
            "selected_candidate_is_target": sum(d["selected_candidate_is_target"] for d in group),
            "point_on_target_body": sum(d["predicted_pixel_part"] == 1 for d in group),
            "point_on_target_handle": sum(d["predicted_pixel_part"] == 2 for d in group),
            "no_pick": sum(d["status"] == "NO_PICK" for d in group), "model_errors": sum(d["status"] == "model_error" for d in group)}
    (run.path/"stage_diagnostics.json").write_text(json.dumps({"summary": summary, "details": details,
        "gt_usage": "post-hoc only; annotations never enter predict()"}, indent=2)+"\n")
    return summary


def evaluate_pipeline(project, experiment, checkpoint, run, robot=True):
    if checkpoint is None: raise ValueError("Provide a trained checkpoint")
    sys.path.insert(0, str(project))
    from common.validation import evaluate_predictions, evaluate_saved_picking
    predictor = Predictor(checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    traced = TracedPredictor(predictor, run.path/"public_input_stage_traces.jsonl")
    prediction_dir, table = evaluate_predictions(traced, max_level=3, data_root=project/"dataset", views=VIEWS,
        model_name="cupgraph_convnext_v1", output_root=run.path, checkpoint=checkpoint, use_wandb=False)
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
              "prediction_dir": str(prediction_dir), "prediction_summary": json.loads((prediction_dir/"prediction_summary.json").read_text())}
    run.event("prediction_complete", result["prediction_summary"])
    result["stage_diagnostics"] = stage_diagnostics(project, prediction_dir, run.path/"public_input_stage_traces.jsonl", run)
    if robot:
        picking_table = evaluate_saved_picking(prediction_dir, data_root=project/"dataset", robot_workers=2, use_wandb=False)
        picking_dir = Path(picking_table.attrs["output"])
        summary = json.loads((picking_dir/"summary.json").read_text())
        result.update(picking_dir=str(picking_dir), picking_summary=summary)
        result["comparison"] = {"baseline_sw": {"successes": 281, "requests": 546},
            "baseline_4view": {"implementation_id": "improved_bev_v1", "successes": 347, "requests": 546},
            "cupgraph_convnext_v1": {"successes": summary["successes"], "requests": summary["requests"]}}
    (run.path/"evaluation_summary.json").write_text(json.dumps(result, indent=2)+"\n")
    registry_path = experiment.parent/"registry.json"
    registry = json.loads(registry_path.read_text())
    entry = registry["experiments"]["cupgraph_convnext_v1"]
    entry.update(status="robot_evaluated" if robot else "prediction_evaluated", latest_run=str(run.path.relative_to(project)),
                 checkpoint=str(Path(checkpoint).relative_to(project)))
    if robot: entry.update(successes=result["picking_summary"]["successes"], requests=546)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2)+"\n")
    return result
