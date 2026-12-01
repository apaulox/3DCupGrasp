"""Rank observed handle points by predicted closure contact and stable lift."""

import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cupgraph_clip_graspcritic.inference import Predictor as ClipPredictor
from experiments.cupgraph_graspcritic_v2.inference import (
    VIEWS, critic_probabilities, generate_handle_candidates, handle_bbox, handle_input,
)

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
BASELINE = ROOT / "weights/cupgraph_clip_top_graspcritic.pth"

# Static Panda collision mesh extents in meters, relative to panda_grasptarget.
# The left jaw moves along +Y and the right jaw mirrors it along -Y.
FINGER_HALF_X = .0105
FINGER_Z = (-.0465, .00725)
FINGER_EXTENSION_Y = .0264
PALM_HALF_X = .03164
PALM_HALF_Y = .104
PALM_Z = (-.13093, -.03904)
CLOSED_HALF_GAP = .002


def handle_batch(model, observations, scene, cup):
    config = model.config["handle"]
    images, boxes, views = [], [], []
    for view in VIEWS:
        box = handle_bbox(scene, cup, view, config["region_margin_m"])
        if box:
            tensor, _ = handle_input(observations[view], scene, cup, view, box, config["crop_size"])
            boxes.append(box)
            views.append(view)
            images.append(tensor)
    if not images:
        return None, views, boxes
    return model.handle(torch.stack(images).to(model.device)).softmax(1), views, boxes


def voxel_points(clouds, resolution):
    if not clouds:
        return np.empty((0, 3), np.float32)
    points = np.concatenate(clouds)
    _, unique = np.unique(np.rint(points / resolution).astype(np.int32), axis=0, return_index=True)
    return points[unique]


def observed_clouds(scene, cup, probabilities, views, boxes):
    context, body, handle = [], [], []
    for xyz, valid in scene["rasters"].values():
        points = xyz[::2, ::2]
        region = np.linalg.norm(points[..., :2] - cup["center_xy_m"], axis=-1) < cup["radius_m"] + .13
        keep = (valid[::2, ::2] & region & (points[..., 2] > .005) & (points[..., 2] < .43))
        context.append(points[keep])
    for probability, view, box in zip(probabilities, views, boxes, strict=True):
        x0, y0, x1, y1 = box
        data = F.interpolate(probability[None].float(), size=(y1-y0, x1-x0),
                             mode="bilinear", align_corners=False)[0].cpu().numpy()
        xyz, valid = scene["rasters"][view]
        points = xyz[y0:y1, x0:x1]
        keep = valid[y0:y1, x0:x1] & (points[..., 2] > .015) & (points[..., 2] < .20)
        body.append(points[keep & (data[1] >= .55)])
        handle.append(points[keep & (data[2] >= .55)])
    return voxel_points(context, .003), voxel_points(body, .0025), voxel_points(handle, .0018)


def rotation_matrix(quaternion):
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    return np.asarray([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def inside_count(points, lower, upper):
    return math.log1p(np.count_nonzero(((points >= lower) & (points <= upper)).all(axis=1)))


def swept_features(points, half_open, approach, padding):
    x = FINGER_HALF_X + padding
    y_outer = half_open + FINGER_EXTENSION_Y + padding
    y_inner = half_open - padding
    zlo, zhi = FINGER_Z[0] - approach - padding, FINGER_Z[1] + padding
    left = inside_count(points, (-x, y_inner, zlo), (x, y_outer, zhi))
    right = inside_count(points, (-x, -y_outer, zlo), (x, -y_inner, zhi))
    palm = inside_count(points, (-PALM_HALF_X-padding, -PALM_HALF_Y-padding, PALM_Z[0]-approach-padding),
                        (PALM_HALF_X+padding, PALM_HALF_Y+padding, PALM_Z[1]+padding))
    # Body or clutter in the jaws' swept region can prevent a clean pinch.
    closing = inside_count(points, (-x, -y_outer, FINGER_Z[0]-padding), (x, y_outer, zhi))
    return [left, right, palm, closing]


def handle_features(points, half_open, margin):
    x, y, z = points.T
    pad = (np.abs(x) <= FINGER_HALF_X + margin) & (z >= FINGER_Z[0] - margin) & (z <= FINGER_Z[1] + margin)
    jaw_band = pad & (np.abs(y) <= half_open + margin)
    # The observed surface need not be complete on both sides, so give the
    # classifier counts and a separate indicator for jointly observed support.
    left = y[jaw_band & (y >= CLOSED_HALF_GAP)]
    right = -y[jaw_band & (y <= -CLOSED_HALF_GAP)]
    left_span = float(np.quantile(left, .80)) if len(left) else 0.
    right_span = float(np.quantile(right, .80)) if len(right) else 0.
    return [math.log1p(len(left)), math.log1p(len(right)), float(bool(len(left) and len(right))),
            left_span, right_span, left_span + right_span, abs(left_span - right_span),
            math.log1p(np.count_nonzero(jaw_band))]


def contact_features(candidates, clouds, cup):
    rows = []
    for c in candidates:
        command = c["command"]
        position = np.asarray(command["position_world"])
        rotation = rotation_matrix(command["quaternion_xyzw"])
        context, body, handle = ((points - position) @ rotation for points in clouds)
        half_open = command["opening_m"] / 2
        approach = command["approach_distance_m"]
        point = np.asarray(c["prediction"]["world_xyz_m"])
        radial = np.linalg.norm(position[:2] - cup["center_xy_m"])
        facts = [position[2], position[2]-point[2], position[2]-FINGER_Z[1],
                 radial-cup["radius_m"], c["prediction"]["handle_probability"], c["legacy_score"]]
        for pad in (0., .006):
            facts.extend(swept_features(context, half_open, approach, pad))
            facts.extend(swept_features(body, half_open, approach, pad))
            facts.extend(handle_features(handle, half_open, pad))
        rows.append(facts)
    data = np.asarray(rows, dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError("Contact features must be finite")
    return data


def choose_candidate(base, legacy, hold, contact, policy):
    primary = int(np.argmax(base + 1e-5 * legacy))
    if not policy["enabled"]:
        return primary
    combined = (1 - policy["contact_weight"]) * hold + policy["contact_weight"] * contact
    fusion = (1 - policy["weight"]) * base + policy["weight"] * combined
    picked = int(np.argmax(fusion + 1e-5 * legacy))
    if (hold[picked] < policy["min_hold"] or
            fusion[picked] - fusion[primary] < policy["margin"] or
            contact[picked] - contact[primary] < policy["min_contact_gain"]):
        return primary
    return picked


class Predictor(ClipPredictor):
    def __init__(self, checkpoint=None, device="cpu", *, ranker_path=None):
        checkpoint = BASELINE if checkpoint is None else Path(checkpoint)
        super().__init__(checkpoint, device, policy_path=checkpoint.parent / "cupgraph_clip_top_policy.json",
                         grasp_modes=("ungated",))
        ranker_path = checkpoint.parent / "contact_ranker.pth" if ranker_path is None else Path(ranker_path)
        self.contact_ranker = torch.load(ranker_path, map_location="cpu", weights_only=True)
        if self.contact_ranker["schema"] != "cupgraph_grasp_contact_v1":
            raise ValueError("Unexpected contact ranker checkpoint")
        self.last_rank = {}

    @torch.inference_mode()
    def grasp(self, observations, scene, cup):
        probabilities, views, boxes = handle_batch(self, observations, scene, cup)
        if probabilities is None:
            return {"status": "NO_PICK", "reason": "Selected cup has no observed handle search region"}, [], {}
        candidates = generate_handle_candidates(
            probabilities, views, boxes, observations, scene, cup, self.config["handle"], self.prior,
            self.critic["proposal_config"],
        )
        if not candidates:
            return {"status": "NO_PICK", "reason": "Selected cup has no valid handle surface candidate"}, [], {}
        legacy = np.asarray([c["legacy_score"] for c in candidates])
        base = critic_probabilities([c["features"] for c in candidates], self.critic)
        clouds = observed_clouds(scene, cup, probabilities, views, boxes)
        x = contact_features(candidates, clouds, cup)
        hold = critic_probabilities(x, self.contact_ranker["hold"])
        contact = critic_probabilities(x, self.contact_ranker["contact"])
        primary = int(np.argmax(base + 1e-5 * legacy))
        picked = choose_candidate(base, legacy, hold, contact, self.contact_ranker["policy"])
        self.last_rank = {"candidate_count": len(candidates), "original_index": primary, "chosen_index": picked,
                          "original": candidates[primary]["prediction"], "chosen": candidates[picked]["prediction"],
                          "original_hold": float(hold[primary]), "chosen_hold": float(hold[picked]),
                          "original_contact": float(contact[primary]), "chosen_contact": float(contact[picked])}
        detail = [{"view": c["prediction"]["selected_view"], "pixel_uv": c["prediction"]["pixel_uv"],
                   "old_critic": float(base[i]), "hold": float(hold[i]), "contact": float(contact[i])}
                  for i, c in enumerate(candidates)]
        return dict(candidates[picked]["prediction"]), detail, {}

    def predict(self, observations, request):
        self.last_rank = {}
        pred = super().predict(observations, request)
        if pred["status"] == "NO_PICK":
            return pred
        return {key: pred[key] for key in ("status", "selected_view", "pixel_uv", "world_xyz_m")}
