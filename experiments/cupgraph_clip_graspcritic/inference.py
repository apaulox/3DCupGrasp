"""Selective same-color CLIP reranking followed by the original V2 grasp scorer."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cupgraph_convnext_v1.inference import COLORS, PATTERNS, VIEWS
from experiments.cupgraph_foundation.inference import PATTERN_DESCRIPTIONS, clip_crop
from experiments.cupgraph_graspcritic_v2.inference import (
    Predictor as V2, build_scene, recognition_crop, handle_bbox, handle_input,
    choose_handle,
)

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
FOUNDATION = EXP.parent / "cupgraph_foundation"
DEFAULT_CHECKPOINT = ROOT / "weights/cupgraph_graspcritic_v2.pth"


class ClipPatterns:
    def __init__(self, device, checkpoint):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        package_dir = str(FOUNDATION / "deps")
        if package_dir not in sys.path:
            sys.path.insert(0, package_dir)
        import clip

        self.device = torch.device(device)
        self.model, self.preprocess = clip.load(str(checkpoint), device=self.device, jit=False)
        self.model.eval()
        self.prompts = [
            f"a close-up photo of a ceramic mug with {desc} on its side"
            for pattern in PATTERNS for desc in PATTERN_DESCRIPTIONS[pattern]
        ]
        with torch.inference_mode():
            text = F.normalize(self.model.encode_text(clip.tokenize(self.prompts).to(self.device)).float(), dim=-1)
            self.text = F.normalize(text.reshape(len(PATTERNS), 2, -1).mean(1), dim=-1)

    @torch.inference_mode()
    def scores(self, observations, scene, cups, visibility, indices, max_views):
        images, owners, views = [], [], {}
        for index in indices:
            cup = cups[index]
            present = [j for j, view in enumerate(VIEWS) if cup["views"][view]["present"]]
            present.sort(key=lambda j: visibility[index, j], reverse=True)
            views[index] = [VIEWS[j] for j in present[:max_views]]
            for view in views[index]:
                images.append(self.preprocess(clip_crop(observations[view], scene, cup, view, None)))
                owners.append(index)
        if not images:
            return {}, views
        features = F.normalize(self.model.encode_image(torch.stack(images).to(self.device)).float(), dim=-1)
        logits = (100 * features @ self.text.T).cpu().numpy()
        owners = np.array(owners)
        return {i: torch.from_numpy(logits[owners == i].mean(0)).log_softmax(-1).numpy()
                for i in indices}, views


def selection_context(color, pattern, request, settings):
    ci, pi = COLORS.index(request["color"]), PATTERNS.index(request["pattern"])
    color_score, pattern_score = color[:, ci], pattern[:, pi]
    raw = color_score * pattern_score
    original = int(raw.argmax())
    anchored = color_score.max() >= settings["color_anchor"]
    corrected = original
    if anchored and color_score[original] < settings["color_floor"]:
        corrected = int(np.where(color_score >= settings["color_anchor"], raw, -np.inf).argmax())

    same_color = (color.argmax(1) == ci) & (color_score >= settings["same_color_min"])
    eligible = np.flatnonzero(same_color).tolist() if same_color[corrected] else []
    competitors = [i for i in eligible if i != corrected]
    log_scores = np.log(raw.clip(1e-12))
    gap = float(log_scores[corrected] - log_scores[competitors].max()) if competitors else None
    return {"original": original, "color_pick": corrected, "eligible": eligible, "gap": gap,
            "color": color_score.tolist(), "pattern": pattern_score.tolist(), "pattern_index": pi}


def should_rerank(context, policy):
    if not policy["enabled"] or len(context["eligible"]) < 2:
        return False
    return (context["gap"] <= policy["max_log_gap"] or
            context["pattern"][context["color_pick"]] <= policy["low_pattern_score"])


def decide(context, view_scores, policy):
    incumbent = context["color_pick"]
    if not should_rerank(context, policy):
        return incumbent
    eligible = context["eligible"]
    clr = np.asarray(context["color"])[eligible]
    pattern = np.asarray(context["pattern"])[eligible]
    clip_score = np.asarray([view_scores[i][context["pattern_index"]] for i in eligible])
    weight = policy["clip_weight"]
    scores = np.log(clr.clip(1e-12)) + (1-weight)*np.log(pattern.clip(1e-12)) + weight*clip_score
    current = eligible.index(incumbent)
    best = int(scores.argmax())
    if (scores[best]-scores[current] >= policy["fused_margin"]
            and clip_score[best]-clip_score[current] >= policy["clip_margin"]):
        return eligible[best]
    return incumbent


class Predictor(V2):
    def __init__(self, checkpoint=None, device="cpu", policy_path=None, grasp_modes=("gated",)):
        super().__init__(DEFAULT_CHECKPOINT if checkpoint is None else checkpoint, device)
        cfg_path = EXP / "config.json"
        self.rerank_config = json.loads(cfg_path.read_text())
        if policy_path is None:
            latest = Path((EXP / "LATEST_RUN.txt").read_text().strip())
            policy_path = latest / "policy.json"
        saved = json.loads(Path(policy_path).read_text())
        self.rerank_config = saved["config"]
        self.policy = saved["selection"]
        self.clip_model = ClipPatterns(self.device, ROOT / self.rerank_config["clip_checkpoint"])
        self.grasp_modes = tuple(grasp_modes)

    @torch.inference_mode()
    def scene_features(self, observations):
        scene = build_scene(observations, self.config)
        cups = [c for c in scene["cups"] if any(c["views"][v]["present"] for v in VIEWS)]
        if not cups:
            return scene, cups, None
        config = self.config["recognition"]
        crops = torch.stack([recognition_crop(observations[v], scene, c, v, config["crop_size"])
                             for c in cups for v in VIEWS])
        encoded = torch.cat([self.recognizer.encode(b.to(self.device))
                             for b in crops.split(config["feature_batch_size"])])
        present = torch.tensor([[c["views"][v]["present"] for v in VIEWS] for c in cups], device=self.device)
        recognition = self.recognizer.classify(encoded.reshape(len(cups), len(VIEWS), -1), present)
        return scene, cups, {"color": recognition["color"].softmax(-1).cpu().numpy(),
                             "pattern": recognition["pattern"].softmax(-1).cpu().numpy(),
                             "visibility": recognition["visibility"].sigmoid().cpu().numpy()}

    def grasp(self, observations, scene, cup):
        images, boxes, views = [], [], []
        cfg = self.config["handle"]
        for view in VIEWS:
            box = handle_bbox(scene, cup, view, cfg["region_margin_m"])
            if box:
                tensor, _ = handle_input(observations[view], scene, cup, view, box, cfg["crop_size"])
                images.append(tensor)
                boxes.append(box)
                views.append(view)
        if not images:
            return {"status": "NO_PICK", "reason": "Selected cup has no observed handle search region"}, [], {}
        probabilities = self.handle(torch.stack(images).to(self.device)).softmax(1)
        args = (probabilities, views, boxes, observations, scene, cup, cfg, self.prior)
        gated, handles = choose_handle(*args, self.critic)
        others = {}
        if "ungated" in self.grasp_modes:
            if handles:
                j = int(np.argmax(np.array([c["predicted_grasp_success"] for c in handles], dtype=np.float32)
                                  + np.asarray([c["legacy_score"] for c in handles]) * 1e-5))
                best = handles[j]
                if best["selected"]:
                    others["ungated"] = gated.copy()
                else:
                    view_index = views.index(best["view"])
                    x0,y0,x1,y1 = boxes[view_index]
                    u,v = best["pixel_uv"]
                    probability = F.interpolate(probabilities[view_index][None].float(), size=(y1-y0,x1-x0),
                                                 mode="bilinear", align_corners=False)[0,2,v-y0,u-x0]
                    others["ungated"] = {
                        **gated, "selected_view": best["view"], "pixel_uv": best["pixel_uv"],
                        "world_xyz_m": best["world_xyz_m"], "handle_probability": float(probability),
                        "grasp_success_probability": best["predicted_grasp_success"],
                        "legacy_handle_score": best["legacy_score"],
                    }
            else:
                others["ungated"] = gated.copy()
        return gated, handles, others

    @torch.inference_mode()
    def predict(self, observations, request):
        start = time.perf_counter()
        scene, cups, features = self.scene_features(observations)
        debug = {"selected_candidate": None, "original_candidate": None,
                 "color_candidate": None, "clip_called": False, "candidates": []}
        self.last_debug = debug
        if not cups:
            return {"status": "NO_PICK", "reason": "No multi-view RGB-D cup candidate"}
        context = selection_context(features["color"], features["pattern"], request, self.rerank_config)
        debug["clip_called"] = should_rerank(context, self.policy)
        clip_scores, used_views = {}, {}
        if debug["clip_called"]:
            clip_scores, used_views = self.clip_model.scores(observations, scene, cups, features["visibility"],
                                                             context["eligible"], self.rerank_config["clip_views"])
        selected = decide(context, clip_scores, self.policy)
        names = [cup["candidate_id"] for cup in cups]
        debug.update(original_candidate=names[context["original"]], color_candidate=names[context["color_pick"]],
                     selected_candidate=names[selected], context=context)
        debug["candidates"] = [
            {**c, "requested_color": context["color"][i], "requested_pattern": context["pattern"][i],
             "clip_pattern_log_scores": clip_scores[i].tolist() if i in clip_scores else None,
             "clip_views": used_views.get(i, [])} for i, c in enumerate(cups)
        ]
        prediction, handles, variants = self.grasp(observations, scene, cups[selected])
        for result in (prediction, *variants.values()):
            if result["status"] == "PICK":
                result.update(selector_version="cupgraph_clip_graspcritic",
                              color_probability=context["color"][selected],
                              pattern_probability=context["pattern"][selected])
        debug.update(handle_candidates=handles, variant_predictions=variants, total_seconds=time.perf_counter()-start)
        return prediction

