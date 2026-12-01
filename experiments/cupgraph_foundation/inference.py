"""CupGraph with detector evidence, image-text reranking, and prompted masks."""
from pathlib import Path
import os
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from experiments.cupgraph_convnext_v1.inference import (
    Predictor as V1Predictor, COLORS, PATTERNS, VIEWS, build_scene,
    choose_handle, handle_bbox, handle_input, recognition_crop,
)

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
DEFAULT_CHECKPOINT = ROOT / "weights/cupgraph_convnext_v1.pth"

PATTERN_DESCRIPTIONS = {
    "plain": ("no painted decoration", "a solid color with no printed motif"),
    "flower": ("a floral illustration", "a printed flower with petals"),
    "bird": ("an illustration of a bird", "a decorative bird motif"),
    "leaf": ("an illustration of leaves", "a printed leaf with no flowers"),
    "stripes": ("a series of parallel stripes", "printed lines wrapping around the cup"),
}


def match_detections(cups, views, detections, min_iou):
    """Link a 2-D detection to at most one existing metric cup per view."""
    assignments = {cup["candidate_id"]: {} for cup in cups}
    for view in views:
        pairs = []
        for ci, cup in enumerate(cups):
            body = cup["views"][view]["body_bbox"]
            if body is None:
                continue
            b = np.asarray(body, dtype=np.float32)
            for di, (box, confidence) in enumerate(detections[view]):
                intersection = np.maximum(np.minimum(b[2:], box[2:]) - np.maximum(b[:2], box[:2]), 0).prod()
                union = (b[2:]-b[:2]).prod() + (box[2:]-box[:2]).prod() - intersection
                iou = float(intersection / max(union, 1.0))
                if iou >= min_iou:
                    pairs.append((iou * (0.7 + 0.3 * confidence), ci, di))
        used_cups, used_boxes = set(), set()
        for _, ci, di in sorted(pairs, reverse=True):
            if ci in used_cups or di in used_boxes:
                continue
            box, conf = detections[view][di]
            assignments[cups[ci]["candidate_id"]][view] = {
                "box": [int(round(x)) for x in box], "confidence": float(conf)}
            used_cups.add(ci)
            used_boxes.add(di)
    return assignments


def clip_crop(observation, scene, cup, view, detection):
    body = np.asarray(cup["views"][view]["body_bbox"], dtype=int)
    if detection:
        detected = np.asarray(detection["box"], dtype=int)
        overlap = np.r_[np.maximum(body[:2], detected[:2]), np.minimum(body[2:], detected[2:])]
        if (overlap[2:]-overlap[:2]).prod() >= 0.65 * (body[2:]-body[:2]).prod():
            body = overlap
    x0, y0, x1, y1 = body
    rgb = observation["rgb"][y0:y1, x0:x1].copy()
    xyz, valid = scene["rasters"][view]
    points = xyz[y0:y1, x0:x1]
    radial = np.linalg.norm(points[..., :2] - cup["center_xy_m"], axis=-1)
    keep = (valid[y0:y1, x0:x1] & (radial < cup["radius_m"]+.014)
            & (points[..., 2] > .020) & (points[..., 2] < .18))
    rgb[~keep] = 128
    # Square padding preserves all pixels under CLIP's resize and center crop.
    h, w = rgb.shape[:2]
    padded = Image.new("RGB", (max(h, w), max(h, w)), (128, 128, 128))
    padded.paste(Image.fromarray(rgb), ((max(h, w) - w)//2, (max(h, w) - h)//2))
    return padded


class FoundationModels:
    def __init__(self, device, assets):
        if (EXP / "deps").is_dir():
            sys.path.insert(0, str(EXP / "deps"))
        os.environ.setdefault("YOLO_CONFIG_DIR", str(EXP / "cache"))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        # Ultralytics uses this key to suppress its optional analytics.
        os.environ.setdefault("YOLO_TELEMETRY", "false")
        import clip
        from ultralytics import YOLO, SAM, settings

        settings.update({"sync": False})
        self.device = str(device)
        self.assets = Path(assets)
        for name in ("yolov8n.pt", "ViT-B-32.pt", "mobile_sam.pt"):
            if not (self.assets / name).is_file():
                raise FileNotFoundError(self.assets / name)
        self.detector = YOLO(self.assets / "yolov8n.pt")
        self.cup_class = next(i for i, name in self.detector.names.items() if name == "cup")
        self.sam = SAM(self.assets / "mobile_sam.pt")
        self.clip, self.preprocess = clip.load(str(self.assets / "ViT-B-32.pt"), device=device, jit=False)
        self.clip.eval()
        prompts = [f"a close-up photo of a ceramic mug with {desc} on its side"
                   for pattern in PATTERNS for desc in PATTERN_DESCRIPTIONS[pattern]]
        text = F.normalize(self.clip.encode_text(clip.tokenize(prompts).to(device)).float(), dim=-1)
        self.pattern_text = F.normalize(text.reshape(len(PATTERNS), 2, -1).mean(1), dim=-1)
        self.bgr = None

    @torch.inference_mode()
    def detect(self, observations, config):
        self.bgr = {v: np.ascontiguousarray(observations[v]["rgb"][..., ::-1]) for v in VIEWS}
        results = self.detector.predict(list(self.bgr.values()), classes=[self.cup_class],
            conf=config["detector_confidence"], imgsz=512, device=self.device, verbose=False)
        return {v: [(b, float(c)) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
                for v, r in zip(VIEWS, results)}

    @torch.inference_mode()
    def clip_patterns(self, observations, scene, cups, assignments, visibility, max_views):
        images, owners, view_ids = [], [], []
        for i, cup in enumerate(cups):
            cid = cup["candidate_id"]
            possible = [j for j, v in enumerate(VIEWS) if cup["views"][v]["present"]]
            possible.sort(key=lambda j: visibility[i, j] + .15 *
                          assignments[cid].get(VIEWS[j], {}).get("confidence", 0.), reverse=True)
            for j in possible[:max_views]:
                view = VIEWS[j]
                crops = clip_crop(observations[view], scene, cup, view, assignments[cid].get(view))
                images.append(self.preprocess(crops))
                owners.append(i)
                view_ids.append(j)
        features = F.normalize(self.clip.encode_image(torch.stack(images).to(self.device)).float(), dim=-1)
        logits = (100 * features @ self.pattern_text.T).cpu().numpy()
        result = np.zeros((len(cups), len(PATTERNS)), dtype=np.float32)
        used_views = [[] for _ in cups]
        for i in range(len(cups)):
            # Average per-view logits for up to max_views observed crops.
            indices = [j for j, owner in enumerate(owners) if owner == i]
            result[i] = logits[indices].mean(0)
            used_views[i] = [VIEWS[view_ids[j]] for j in indices]
        return torch.from_numpy(result).log_softmax(-1).numpy(), used_views

    @torch.inference_mode()
    def segment(self, view, box):
        result = self.sam.predict(self.bgr[view], bboxes=[box], device=self.device,
                                  imgsz=1024, verbose=False)[0]
        if result.masks is None or not len(result.masks.data):
            return None
        mask = result.masks.data[0].cpu().numpy().astype(bool)
        if mask.shape != self.bgr[view].shape[:2]:
            mask = np.asarray(Image.fromarray(mask).resize(
                self.bgr[view].shape[:2][::-1], Image.Resampling.NEAREST))
        return mask


class Predictor(V1Predictor):
    def __init__(self, checkpoint=None, device="cpu", config=None, assets=None):
        super().__init__(DEFAULT_CHECKPOINT if checkpoint is None else checkpoint, device)
        if config is None:
            import json
            config = json.loads((EXP / "config.json").read_text())
        self.foundation_config = config
        self.foundation = FoundationModels(self.device, assets if assets is not None else EXP / "weights")
        self.last_visuals = {}

    def grasp(self, observations, scene, cup, detections):
        cfg = self.config["handle"]
        images, boxes, views = [], [], []
        for view in VIEWS:
            box = handle_bbox(scene, cup, view, cfg["region_margin_m"])
            if box:
                image, _ = handle_input(observations[view], scene, cup, view, box, cfg["crop_size"])
                images.append(image)
                boxes.append(box)
                views.append(view)
        if not images:
            return {"status": "NO_PICK", "reason": "Selected cup has no observed handle search region"}, {
                "sam": "skipped_no_crop"}
        probabilities = self.handle(torch.stack(images).to(self.device)).softmax(1)
        args = (probabilities, views, boxes, observations)
        previous, choices = choose_handle(*args, scene, cup, cfg, self.prior)
        info = {"before_sam": previous, "sam": "skipped_high_score", "candidate_views": choices}
        if previous["status"] != "PICK":
            info["sam"] = "skipped_no_valid_surface"
            return previous, info
        view = previous["selected_view"]
        u, v = previous["pixel_uv"]
        box = next(x["pixel_uv"] for x in choices if x["view"] == view)
        assert box == [u, v]
        score = next(x["best_score"] for x in choices if x["view"] == view)
        detected = detections.get(view)
        base_box = cup["views"][view]["body_bbox"] or boxes[views.index(view)]
        prompt = list(detected["box"] if detected else base_box)
        margin = self.foundation_config["sam_box_margin_px"]
        prompt = [min(prompt[0], u)-margin, min(prompt[1], v)-margin,
                  max(prompt[2], u+1)+margin, max(prompt[3], v+1)+margin]
        image_h, image_w = observations[view]["rgb"].shape[:2]
        prompt = np.clip(prompt, [0, 0, 1, 1], [image_w-1, image_h-1, image_w, image_h]).tolist()
        if score >= self.foundation_config["sam_score_trigger"]:
            return previous, info
        info.update(sam="attempted", sam_view=view, sam_box=prompt)
        mask = self.foundation.segment(view, prompt)
        if mask is None:
            info["sam"] = "empty_mask"
            return previous, info
        self.last_visuals["sam_mask"] = mask
        self.last_visuals["sam_view"] = view
        # Accept the mask only if it agrees with body AND a visible handle region.
        x0, y0, x1, y1 = boxes[views.index(view)]
        local = mask[y0:y1, x0:x1]
        p = F.interpolate(probabilities[views.index(view)][None], local.shape, mode="bilinear",
                          align_corners=False)[0].cpu().numpy()
        body, handle = p[1] > .5, p[2] > .5
        body_coverage = float((local & body).sum() / max(body.sum(), 1))
        handle_coverage = float((local & handle).sum() / max(handle.sum(), 1))
        info.update(sam_body_coverage=body_coverage, sam_handle_coverage=handle_coverage,
                    sam_input_pixel_inside=bool(mask[v, u]))
        if body_coverage < .6 or handle_coverage < .6:
            info["sam"] = "rejected_low_agreement"
            return previous, info
        if mask[v, u]:
            info["sam"] = "confirmed"
            return previous, info
        xyz, valid = scene["rasters"][view]
        masked = {**scene, "rasters": {**scene["rasters"], view: (xyz, valid & mask)}}
        revised, _ = choose_handle(*args, masked, cup, cfg, self.prior)
        info["sam"] = "adjusted" if revised["status"] == "PICK" else "fallback_no_valid_point"
        return (revised if revised["status"] == "PICK" else previous), info

    @torch.inference_mode()
    def predict(self, observations, request):
        self.last_visuals = {}
        debug = {"stages": {}, "candidates": []}
        self.last_debug = debug
        start = time.perf_counter()
        scene = build_scene(observations, self.config)
        cups = [c for c in scene["cups"] if any(c["views"][v]["present"] for v in VIEWS)]
        if not cups:
            return {"status": "NO_PICK", "reason": "No multi-view RGB-D cup candidate"}
        config = self.foundation_config
        debug["stages"]["geometry_seconds"] = time.perf_counter()-start
        tick = time.perf_counter()
        detections = self.foundation.detect(observations, config)
        matches = match_detections(cups, VIEWS, detections, config["match_iou"])
        debug["yolo_detection_counts"] = {v: len(boxes) for v, boxes in detections.items()}
        debug["stages"]["yolo_seconds"] = time.perf_counter()-tick
        tick = time.perf_counter()
        rcfg = self.config["recognition"]
        crops = torch.stack([recognition_crop(observations[v], scene, c, v, rcfg["crop_size"])
                             for c in cups for v in VIEWS])
        features = torch.cat([self.recognizer.encode(batch.to(self.device))
                             for batch in crops.split(rcfg["feature_batch_size"])]).reshape(len(cups), len(VIEWS), -1)
        present = torch.tensor([[c["views"][v]["present"] for v in VIEWS] for c in cups], device=self.device)
        classification = self.recognizer.classify(features, present)
        color = classification["color"].softmax(-1).cpu().numpy()[:, COLORS.index(request["color"])]
        pattern = classification["pattern"].softmax(-1).cpu().numpy()[:, PATTERNS.index(request["pattern"])]
        visibility = classification["visibility"].sigmoid().cpu().numpy()
        raw = color * pattern
        detector_support = np.asarray([sum(d["confidence"] for d in matches[c["candidate_id"]].values())
                                       / max(sum(v["present"] for v in c["views"].values()), 1)
                                       for c in cups])
        yolo_gain = config["detector_weight"] * detector_support
        base = np.log(color.clip(1e-9)) + np.log(pattern.clip(1e-9))
        debug["stages"]["recognition_seconds"] = time.perf_counter()-tick
        v1_index = int(raw.argmax())
        yolo_index = int((base + yolo_gain).argmax())
        score = base + yolo_gain
        order = np.sort(raw)
        gap = float(order[-1]-order[-2]) if len(order)>1 else 1.0
        use_clip = len(cups)>1 and (order[-1] < config["clip_low_score"] or gap < config["clip_margin"])
        clip_views = [[] for _ in cups]
        clip_value = [None for _ in cups]
        color_rank = score.copy()
        if use_clip:
            tick = time.perf_counter()
            # Ignore a strong color mismatch when another candidate has strong color evidence.
            if color.max() >= config["color_anchor"]:
                color_rank = np.where(color >= config["color_floor"], score, -np.inf)
            text_match, clip_views = self.foundation.clip_patterns(
                observations, scene, cups, matches, visibility, config["clip_max_views"])
            clip_value = text_match[:, PATTERNS.index(request["pattern"])].tolist()
            weight = config["clip_weight"]
            score = (np.log(color.clip(1e-9)) + (1-weight)*np.log(pattern.clip(1e-9))
                     + weight * np.asarray(clip_value) + yolo_gain)
            if color.max() >= config["color_anchor"]:
                score = np.where(color >= config["color_floor"], score, -np.inf)
            debug["stages"]["clip_seconds"] = time.perf_counter()-tick
        selected = int(score.argmax())
        ids = [c["candidate_id"] for c in cups]
        debug.update(v1_candidate=ids[v1_index], yolo_candidate=ids[yolo_index],
                     yolo_color_candidate=ids[int(color_rank.argmax())], selected_candidate=ids[selected],
                     used_clip=bool(use_clip))
        debug["candidates"] = [{"candidate_id": c["candidate_id"], "views": c["views"],
            "yolo": matches[ids[i]], "color": float(color[i]), "pattern": float(pattern[i]),
            "clip_requested_log_probability": clip_value[i], "clip_views": clip_views[i]}
            for i, c in enumerate(cups)]
        tick = time.perf_counter()
        prediction, info = self.grasp(observations, scene, cups[selected], matches[ids[selected]])
        debug["grasp"] = info
        debug["stages"]["handle_and_sam_seconds"] = time.perf_counter()-tick
        debug["stages"]["total_seconds"] = time.perf_counter()-start
        if prediction["status"] == "PICK":
            prediction.update(selector_version="cupgraph_foundation",
                              color_probability=float(color[selected]), pattern_probability=float(pattern[selected]))
        return prediction

