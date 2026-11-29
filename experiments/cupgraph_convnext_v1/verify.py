"""Pipeline contract, geometry, immutable input and isolated offline CPU checks."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
import torch
from inference import Predictor, VIEWS, pixel_to_world, world_to_pixel, fit_cup_circles
from data import read_rows, load_public_observations
from notebook import make_notebook


def verify_pipeline(project, experiment, config, checkpoint, run):
    if checkpoint is None: raise ValueError("Provide a trained checkpoint")
    source = (experiment/"inference.py").read_text()
    training_environment = Path(checkpoint).parent/"environment.json"
    if training_environment.exists():
        expected = json.loads(training_environment.read_text())["source_sha256"]["inference.py"]
        if hashlib.sha256(source.encode()).hexdigest() != expected:
            raise ValueError("Inference source differs from the source snapshotted for training")
    from common.notebook_submission import inference_source
    from robot.adapter import validate_prediction, command_from_prediction
    notebook = make_notebook(source)
    extracted = inference_source(notebook)
    assert extracted.strip() == source.strip()
    report = {"checks": {}, "checkpoint": str(checkpoint)}
    k = np.array([[510., 0, 255.5], [0, 530., 240.5], [0, 0, 1.]])
    transform = np.eye(4)
    a = .37; transform[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    transform[:3, 3] = [.23, -.21, .40]
    g = {"K": k, "camera_to_world": transform}
    uv, depth = np.array([[4., 500.], [255., 240.], [431., 51.]]), np.array([.4, .7, 1.1])
    world = pixel_to_world(uv, depth, g); recovered, recovered_depth = world_to_pixel(world, g)
    np.testing.assert_allclose(recovered, uv, atol=1e-10)
    np.testing.assert_allclose(recovered_depth, depth, atol=1e-12)
    report["checks"]["calibration_roundtrip_max_px"] = float(np.abs(recovered-uv).max())
    rng = np.random.default_rng(17)
    centers = np.array([[.25, -.2], [.44, -.15], [.67, .08]])
    angle = np.linspace(0, 2*np.pi, 180, endpoint=False)
    xy = np.concatenate([center+np.c_[np.cos(angle), np.sin(angle)]*radius+rng.normal(0, .0004, (len(angle), 2))
                         for center, radius in zip(centers, [.036, .044, .040])])
    cups = fit_cup_circles(xy, config["geometry"])
    assert all(min(np.linalg.norm(np.asarray(c["center_xy_m"])-center) for c in cups) < .006 for center in centers)
    report["checks"]["synthetic_distinct_cup_centers"] = len(cups)
    row = read_rows(project, "val")[0]
    observations = load_public_observations(project/"dataset"/row["scene_path"])
    request = {key: row["request"][key] for key in ("text", "color", "pattern")}
    fingerprints = {v: hashlib.sha256(observations[v]["rgb"].tobytes()+observations[v]["geometry"]["depth_m"].tobytes()).hexdigest() for v in VIEWS}
    predictor = Predictor(checkpoint, device="cuda" if torch.cuda.is_available() else "cpu")
    prediction = predictor.predict(observations, request)
    validate_prediction(prediction, observations); command_from_prediction(observations, prediction)
    json.dumps(predictor.last_debug, allow_nan=False)
    if prediction["status"] == "PICK":
        view, pixel = prediction["selected_view"], prediction["pixel_uv"]
        geometry = observations[view]["geometry"]
        lifted = pixel_to_world(np.asarray(pixel), np.asarray(geometry["depth_m"][pixel[1], pixel[0]]), geometry)
        np.testing.assert_allclose(prediction["world_xyz_m"], lifted, atol=1e-12)
        assert any(c["candidate_id"] == prediction["candidate_id"] for c in predictor.last_debug["candidates"])
    for v in VIEWS:
        assert fingerprints[v] == hashlib.sha256(observations[v]["rgb"].tobytes()+observations[v]["geometry"]["depth_m"].tobytes()).hexdigest()
    report["checks"]["public_input_contract_and_exact_depth"] = prediction
    invalid = copy.deepcopy(observations)
    for v in VIEWS: invalid[v]["geometry"]["depth_valid"][:] = False
    assert predictor.predict(invalid, request)["status"] == "NO_PICK"
    try: predictor.predict({v: observations[v] for v in VIEWS[:-1]}, request)
    except ValueError: report["checks"]["missing_view_rejected"] = True
    else: raise AssertionError("Missing view was accepted")
    report["checks"]["invalid_depth_no_pick"] = True
    del predictor
    arrays = {}
    for view, observation in observations.items():
        arrays[view+"_rgb"] = observation["rgb"]
        for key, value in observation["geometry"].items(): arrays[view+"_"+key] = value
    child = '''
import json, pathlib, socket
import numpy as np
import torch, torchvision
torch.set_num_threads(4)
network_calls = []
def denied(*args, **kwargs):
    network_calls.append(True)
    raise RuntimeError("Network access is forbidden in offline inference")
socket.socket = denied
socket.create_connection = denied
torch.hub.download_url_to_file = denied
namespace = {"__name__": "isolated_cupgraph"}
exec(compile(pathlib.Path("inference.py").read_text(), "inference.py", "exec"), namespace)
fixture = np.load("public_inputs.npz", allow_pickle=False)
observations = {v: {"rgb": fixture[v+"_rgb"], "geometry": {k: fixture[v+"_"+k]
    for k in ["depth_m", "depth_valid", "K", "camera_to_world"]}} for v in ["sw", "se", "ne", "nw"]}
model = namespace["Predictor"](device="cpu")
prediction = model.predict(observations, json.loads(pathlib.Path("request.json").read_text()))
pathlib.Path("result.json").write_text(json.dumps({"prediction": prediction, "network_calls": len(network_calls)}, allow_nan=False))
'''
    with tempfile.TemporaryDirectory(prefix="cupgraph_offline_") as temporary:
        temp = Path(temporary); (temp/"weights").mkdir()
        (temp/"inference.py").write_text(extracted)
        (temp/"request.json").write_text(json.dumps(request))
        np.savez(temp/"public_inputs.npz", **arrays)
        shutil.copy2(checkpoint, temp/"weights/cupgraph_convnext_v1.pth")
        process = subprocess.run([str(project/".venv/bin/python"), "-I", "-c", child], cwd=temp,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True, timeout=90)
        if process.returncode: raise RuntimeError(process.stdout+process.stderr)
        offline = json.loads((temp/"result.json").read_text())
    validate_prediction(offline["prediction"], observations); command_from_prediction(observations, offline["prediction"])
    assert offline["network_calls"] == 0
    report["checks"]["isolated_cpu_offline"] = offline
    report["passed"] = True
    (run.path/"verification.json").write_text(json.dumps(report, indent=2)+"\n")
    return report
