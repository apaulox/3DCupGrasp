"""Public-input-only cup instances -> cross-view recognition -> handle selection.

This entire module is copied into a cafe.inference notebook cell for export.
It never imports data loaders, annotation files, simulator state, or experiment IDs.
"""
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny

VIEWS = ("sw", "se", "ne", "nw")
COLORS = ("red", "blue", "green", "yellow", "black", "white")
PATTERNS = ("plain", "flower", "bird", "leaf", "stripes")
MODEL_VERSION = "cupgraph_pipeline_v1"
WORKSPACE_LOW = np.array([.05, -.65, .015])
WORKSPACE_HIGH = np.array([.85, .50, .85])


def pixel_to_world(uv, z, geometry):
    uv, z = np.asarray(uv, np.float64), np.asarray(z, np.float64)
    if uv.shape[-1:] != (2,) or z.shape != uv.shape[:-1]:
        raise ValueError("Each [u,v] requires one optical camera-Z depth")
    if not np.isfinite(uv).all() or not np.isfinite(z).all() or (z <= 0).any():
        raise ValueError("Finite pixels and positive depth are required")
    pixels = np.concatenate([uv, np.ones(uv.shape[:-1]+(1,))], axis=-1)
    camera = pixels @ np.linalg.inv(np.asarray(geometry["K"], np.float64)).T * z[..., None]
    transform = np.asarray(geometry["camera_to_world"], np.float64)
    return camera @ transform[:3, :3].T + transform[:3, 3]


def world_to_pixel(xyz, geometry):
    transform = np.asarray(geometry["camera_to_world"], np.float64)
    camera = (np.asarray(xyz)-transform[:3, 3]) @ transform[:3, :3]
    projection = camera @ np.asarray(geometry["K"], np.float64).T
    return projection[..., :2]/projection[..., 2:3], camera[..., 2]


def world_raster(observation):
    rgb = np.asarray(observation["rgb"])
    geometry = observation["geometry"]
    z = np.asarray(geometry["depth_m"])
    valid = np.asarray(geometry["depth_valid"], bool) & np.isfinite(z) & (z > 0)
    if z.shape != rgb.shape[:2] or valid.shape != z.shape:
        raise ValueError("RGB/depth dimensions differ")
    v, u = np.indices(z.shape)
    xyz = pixel_to_world(np.stack([u, v], -1), np.where(valid, z, 1), geometry).astype(np.float32)
    xyz[~valid] = 0
    return xyz, valid


def refine_circle(points, center, radius, tolerance):
    for _ in range(3):
        residual = np.abs(np.linalg.norm(points-center, axis=1)-radius)
        support = points[residual <= tolerance]
        if len(support) < 12:
            break
        origin = support.mean(0)
        q = support-origin
        solution, _, _, _ = np.linalg.lstsq(np.c_[2*q, np.ones(len(q))], (q*q).sum(1), rcond=None)
        new_center = solution[:2]+origin
        new_radius = float(np.sqrt(max(solution[2]+(solution[:2]**2).sum(), 1e-12)))
        if not np.isfinite(new_radius) or np.linalg.norm(new_center-center) > .015:
            break
        center, radius = new_center, new_radius
    return center, radius


def fit_cup_circles(xy, config):
    """RANSAC on public RGB-D surfaces; no assumed number of cups or GT centers."""
    xy = np.asarray(xy, np.float64)
    if len(xy) < config["min_circle_support"]:
        return []
    _, ix = np.unique(np.round(xy/config["xy_voxel_m"]).astype(np.int32), axis=0, return_index=True)
    xy = xy[np.sort(ix)]
    if len(xy) > config["max_fit_points"]:
        xy = xy[np.linspace(0, len(xy)-1, config["max_fit_points"], dtype=int)]
    rng = np.random.default_rng(17)
    # Local surface sampling avoids the (1 / number_of_cups)^3 chance of a
    # global triple landing on one small cup. No GT centers guide sampling.
    anchors = rng.integers(0, len(xy), size=config["ransac_trials"])
    triples = []
    neighborhood_radius = 2*config["radius_range_m"][1]+.01
    for anchor in anchors:
        near = np.flatnonzero(((xy-xy[anchor])**2).sum(1) < neighborhood_radius**2)
        if len(near) >= 3:
            b, c = rng.choice(near, 2, replace=False)
            triples.append([anchor, b, c])
    triples = np.asarray(triples, dtype=np.int64)
    if not len(triples):
        return []
    a, b, c = (xy[triples[:, j]] for j in range(3))
    ab, ac = b-a, c-a
    determinant = 2*(ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0])
    keep = np.abs(determinant) > 1e-7
    a, ab, ac, determinant = a[keep], ab[keep], ac[keep], determinant[keep]
    qb, qc = (ab*ab).sum(1), (ac*ac).sum(1)
    centers = a+np.c_[(qb*ac[:, 1]-qc*ab[:, 1])/determinant,
                     (qc*ab[:, 0]-qb*ac[:, 0])/determinant]
    radii = np.linalg.norm(centers-a, axis=1)
    keep = ((radii >= config["radius_range_m"][0]) & (radii <= config["radius_range_m"][1])
            & (centers[:, 0] > WORKSPACE_LOW[0]-.06) & (centers[:, 0] < WORKSPACE_HIGH[0]+.06)
            & (centers[:, 1] > WORKSPACE_LOW[1]-.06) & (centers[:, 1] < WORKSPACE_HIGH[1]+.06))
    centers, radii = centers[keep], radii[keep]
    if not len(centers):
        return []
    residual = np.abs(np.linalg.norm(xy[None]-centers[:, None], axis=-1)-radii[:, None])
    inliers = residual <= config["surface_tolerance_m"]
    counts = inliers.sum(1)
    order = np.argsort(-counts, kind="stable")
    accepted = []
    for index in order:
        if counts[index] < config["min_circle_support"]:
            break
        center, radius = refine_circle(xy, centers[index], float(radii[index]), config["surface_tolerance_m"])
        if not config["radius_range_m"][0] <= radius <= config["radius_range_m"][1]:
            continue
        if any(np.linalg.norm(center-cup["center_xy_m"]) < config["min_center_separation_m"] for cup in accepted):
            continue
        support = xy[np.abs(np.linalg.norm(xy-center, axis=1)-radius) <= config["surface_tolerance_m"]]
        angle = np.arctan2(support[:, 1]-center[1], support[:, 0]-center[0])
        bins = len(np.unique(np.minimum(((angle+np.pi)/(2*np.pi)*24).astype(int), 23)))
        if len(support) < config["min_circle_support"] or bins < config["min_angular_bins"]:
            continue
        accepted.append({"center_xy_m": center.tolist(), "radius_m": float(radius),
                         "support_points": len(support), "angular_bins": bins})
        if len(accepted) >= config["max_candidates"]:
            break
    accepted.sort(key=lambda cup: (cup["center_xy_m"][0], cup["center_xy_m"][1]))
    for index, cup in enumerate(accepted):
        cup["candidate_id"] = f"cup_{index:02d}"  # Runtime geometry ID, never a dataset identifier.
    return accepted


def bbox_from_mask(mask, pad=0.05):
    v, u = np.nonzero(mask)
    if not len(u):
        return None
    height, width = mask.shape
    margin = max(2, int(max(u.max()-u.min()+1, v.max()-v.min()+1)*pad))
    return [max(0, int(u.min())-margin), max(0, int(v.min())-margin),
            min(width, int(u.max())+margin+1), min(height, int(v.max())+margin+1)]


def build_scene(observations, config):
    if set(observations) != set(VIEWS):
        raise ValueError("All four camera observations are required")
    rasters, clouds = {}, []
    gcfg = config["geometry"]
    stride = gcfg["sample_stride"]
    for view in VIEWS:
        xyz, valid = world_raster(observations[view])
        rasters[view] = (xyz, valid)
        sampled = xyz[::stride, ::stride]
        keep = valid[::stride, ::stride] & (sampled[..., 2] > gcfg["z_range_m"][0]) & (sampled[..., 2] < gcfg["z_range_m"][1])
        clouds.append(sampled[keep, :2])
    cups = fit_cup_circles(np.concatenate(clouds, 0), gcfg)
    for cup in cups:
        cup["views"] = {}
        for view in VIEWS:
            xyz, valid = rasters[view]
            radial = np.linalg.norm(xyz[..., :2]-cup["center_xy_m"], axis=-1)
            body = (valid & (xyz[..., 2] > .022) & (xyz[..., 2] < .17)
                    & (radial >= cup["radius_m"]-.020)
                    & (radial <= cup["radius_m"]+gcfg["body_shell_margin_m"]))
            count = int(body.sum())
            present = count >= gcfg["min_view_body_pixels"]
            cup["views"][view] = {"present": present, "body_pixels": count,
                                   "body_bbox": bbox_from_mask(body) if present else None}
    return {"cups": cups, "rasters": rasters}


def letterbox(image, size):
    width, height = image.size
    scale = size/max(width, height)
    resized = image.resize((max(1, round(width*scale)), max(1, round(height*scale))), Image.Resampling.BILINEAR)
    output = Image.new("RGB", (size, size), (128, 128, 128))
    output.paste(resized, ((size-resized.width)//2, (size-resized.height)//2))
    return output


def recognition_crop(observation, scene, cup, view, size):
    info = cup["views"][view]
    if not info["present"]:
        return torch.zeros(3, size, size)
    rgb = np.asarray(observation["rgb"]).copy()
    xyz, valid = scene["rasters"][view]
    radial = np.linalg.norm(xyz[..., :2]-cup["center_xy_m"], axis=-1)
    body = valid & (xyz[..., 2] > .020) & (xyz[..., 2] < .18) & (radial < cup["radius_m"]+.014)
    rgb[~body] = 128
    image = letterbox(Image.fromarray(rgb).crop(info["body_bbox"]), size)
    tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()/255
    return (tensor-tensor.new_tensor([.485, .456, .406])[:, None, None])/tensor.new_tensor([.229, .224, .225])[:, None, None]


class PatternRecognizer(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.backbone = convnext_tiny(weights=None)
        self.backbone.classifier[2] = nn.Identity()
        self.embedding = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, hidden_dim), nn.GELU(), nn.Dropout(.1))
        self.view_pattern = nn.Linear(hidden_dim, 5)
        self.view_color = nn.Linear(hidden_dim, 6)
        self.visibility = nn.Linear(hidden_dim, 1)
        self.cup_pattern = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 5))
        self.cup_color = nn.Linear(2*hidden_dim, 6)

    def encode(self, images):
        return self.backbone(images)

    def classify(self, features, present):
        hidden = self.embedding(features)
        visibility = self.visibility(hidden).squeeze(-1)
        weights = visibility.masked_fill(~present, -1e4).softmax(dim=1)
        mean = (weights[..., None]*hidden).sum(1)
        maximum = hidden.masked_fill(~present[..., None], -1e4).amax(1)
        pooled = torch.cat([mean, maximum], -1)
        return {"pattern": self.cup_pattern(pooled), "color": self.cup_color(pooled),
                "view_pattern": self.view_pattern(hidden), "view_color": self.view_color(hidden),
                "visibility": visibility, "view_weights": weights}


class PartBlock(nn.Sequential):
    def __init__(self, cin, cout, stride=1):
        super().__init__(nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False), nn.GroupNorm(4, cout), nn.SiLU(),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(4, cout), nn.SiLU())


class HandleNet(nn.Module):
    def __init__(self, channels=16):
        super().__init__()
        self.e0 = PartBlock(8, channels)
        self.e1 = PartBlock(channels, 2*channels, 2)
        self.e2 = PartBlock(2*channels, 4*channels, 2)
        self.context = PartBlock(4*channels, 4*channels)
        self.d1 = PartBlock(6*channels, 2*channels)
        self.d0 = PartBlock(3*channels, channels)
        self.output = nn.Conv2d(channels, 3, 1)

    def forward(self, x):
        a, b = self.e0(x), None
        b = self.e1(a)
        c = self.context(self.e2(b))
        d = self.d1(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        return self.output(self.d0(torch.cat([F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1)))


def handle_bbox(scene, cup, view, margin):
    xyz, valid = scene["rasters"][view]
    radial = np.linalg.norm(xyz[..., :2]-cup["center_xy_m"], axis=-1)
    region = valid & (radial < cup["radius_m"]+margin) & (xyz[..., 2] > .015) & (xyz[..., 2] < .19)
    for other in scene["cups"]:
        if other["candidate_id"] != cup["candidate_id"]:
            distance = np.linalg.norm(xyz[..., :2]-other["center_xy_m"], axis=-1)
            region &= distance > other["radius_m"]+.003
    return bbox_from_mask(region, pad=.08) if region.sum() >= 20 else None


def handle_input(observation, scene, cup, view, bbox, size):
    x0, y0, x1, y1 = bbox
    xyz, valid = scene["rasters"][view]
    xs = np.minimum((x0+(np.arange(size)+.5)*(x1-x0)/size).astype(int), x1-1)
    ys = np.minimum((y0+(np.arange(size)+.5)*(y1-y0)/size).astype(int), y1-1)
    sampled = xyz[np.ix_(ys, xs)].copy()
    good = valid[np.ix_(ys, xs)]
    radial = np.linalg.norm(sampled[..., :2]-cup["center_xy_m"], axis=-1)
    sampled[..., :2] = (sampled[..., :2]-cup["center_xy_m"])/.10
    sampled[..., 2] /= .15
    sampled[~good] = 0
    image = Image.fromarray(np.asarray(observation["rgb"])).crop(bbox).resize((size, size), Image.Resampling.BILINEAR)
    rgb = (np.asarray(image, np.float32)/255-.5)/.25
    data = np.concatenate([rgb, sampled, good[..., None], ((radial-cup["radius_m"])/.05)[..., None]], -1)
    return torch.from_numpy(data.astype(np.float32)).permute(2, 0, 1), (ys, xs)


def choose_handle(probabilities, views, boxes, observations, scene, cup, config, prior):
    best, details = None, []
    for probability, view, bbox in zip(probabilities, views, boxes):
        x0, y0, x1, y1 = bbox
        p = F.interpolate(probability[None].float(), size=(y1-y0, x1-x0), mode="bilinear", align_corners=False)[0, 2]
        interior = F.avg_pool2d(p[None, None], 5, stride=1, padding=2)[0, 0]
        score = (p*interior.sqrt()).cpu().numpy()
        confidence = p.cpu().numpy()
        xyz, valid = scene["rasters"][view]
        points = xyz[y0:y1, x0:x1]
        radial = np.linalg.norm(points[..., :2]-cup["center_xy_m"], axis=-1)
        keep = valid[y0:y1, x0:x1].copy() & (confidence >= config["min_probability"])
        keep &= ((points >= WORKSPACE_LOW+.006) & (points <= WORKSPACE_HIGH-.006)).all(-1)
        keep &= (points[..., 2] > .022) & (points[..., 2] < .18)
        keep &= (radial > cup["radius_m"]+config["radial_clearance_m"]) & (radial < cup["radius_m"]+config["region_margin_m"])
        for other in scene["cups"]:
            if other["candidate_id"] != cup["candidate_id"]:
                keep &= np.linalg.norm(points[..., :2]-other["center_xy_m"], axis=-1) > other["radius_m"]+.006
        if prior:
            zterm = ((points[..., 2]-prior["z_mean_m"])/prior["z_std_m"])**2
            gap = radial-cup["radius_m"]
            rterm = ((gap-prior["gap_mean_m"])/prior["gap_std_m"])**2
            score *= .5+.5*np.exp(-.5*(zterm+rterm))
        v, u = np.nonzero(keep)
        if not len(u):
            details.append({"view": view, "valid_handle_candidates": 0})
            continue
        k = int(np.argmax(score[v, u]))
        pixel = [int(u[k]+x0), int(v[k]+y0)]
        # Re-lift the original integer pixel in float64, with its original measured depth.
        g = observations[view]["geometry"]
        point = pixel_to_world(np.asarray(pixel), np.asarray(g["depth_m"][pixel[1], pixel[0]]), g)
        quality = float(score[v[k], u[k]])
        details.append({"view": view, "valid_handle_candidates": len(u), "best_score": quality, "pixel_uv": pixel})
        prediction = {"status": "PICK", "selected_view": view, "pixel_uv": pixel,
                      "world_xyz_m": point.tolist(), "candidate_id": cup["candidate_id"],
                      "handle_probability": float(confidence[v[k], u[k]])}
        if best is None or quality > best[0]:
            best = quality, prediction
    return (best[1] if best else {"status": "NO_PICK", "reason": "Selected cup has no valid handle surface candidate"}), details


class Predictor:
    def __init__(self, checkpoint=None, device="cpu"):
        checkpoint = Path("weights/cupgraph_convnext_v1.pth") if checkpoint is None else Path(checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get("model_version") != MODEL_VERSION:
            raise ValueError("Expected a CupGraph pipeline checkpoint")
        self.config = saved["config"]
        self.device = torch.device(device)
        self.recognizer = PatternRecognizer(self.config["recognition"]["hidden_dim"]).to(self.device)
        self.recognizer.load_state_dict(saved["recognizer"])
        self.recognizer.eval()
        self.handle = HandleNet(self.config["handle"]["base_channels"]).to(self.device)
        self.handle.load_state_dict(saved["handle"])
        self.handle.eval()
        self.prior = saved.get("grasp_prior")
        self.last_debug = {}

    @torch.inference_mode()
    def predict(self, observations, request):
        started = time.perf_counter()
        scene = build_scene(observations, self.config)
        cups = [cup for cup in scene["cups"] if any(cup["views"][v]["present"] for v in VIEWS)]
        debug = {"stages": {}, "candidates": [], "selected_candidate": None}
        debug["stages"]["geometry_seconds"] = time.perf_counter()-started
        if not cups:
            self.last_debug = debug
            return {"status": "NO_PICK", "reason": "No multi-view RGB-D cup candidate"}
        crops = torch.stack([recognition_crop(observations[v], scene, cup, v, self.config["recognition"]["crop_size"])
                             for cup in cups for v in VIEWS])
        features = []
        for batch in crops.split(self.config["recognition"]["feature_batch_size"]):
            features.append(self.recognizer.encode(batch.to(self.device)))
        features = torch.cat(features).reshape(len(cups), 4, -1)
        present = torch.tensor([[cup["views"][v]["present"] for v in VIEWS] for cup in cups], device=self.device)
        recognition = self.recognizer.classify(features, present)
        pattern = recognition["pattern"].softmax(-1).cpu().numpy()
        color = recognition["color"].softmax(-1).cpu().numpy()
        visibility = recognition["visibility"].sigmoid().cpu().numpy()
        view_weights = recognition["view_weights"].cpu().numpy()
        view_pattern = recognition["view_pattern"].softmax(-1).cpu().numpy()
        scores = color[:, COLORS.index(request["color"])]*pattern[:, PATTERNS.index(request["pattern"])]
        selected = int(np.argmax(scores))
        for index, cup in enumerate(cups):
            debug["candidates"].append({**cup, "pattern_probabilities": pattern[index].tolist(),
                "color_probabilities": color[index].tolist(), "requested_score": float(scores[index]),
                "view_visibility": visibility[index].tolist(), "view_weights": view_weights[index].tolist(),
                "view_pattern_probabilities": view_pattern[index].tolist()})
        cup = cups[selected]
        debug["selected_candidate"] = cup["candidate_id"]
        debug["stages"]["recognition_seconds"] = time.perf_counter()-started-debug["stages"]["geometry_seconds"]
        images, boxes, views = [], [], []
        for view in VIEWS:
            bbox = handle_bbox(scene, cup, view, self.config["handle"]["region_margin_m"])
            if bbox:
                tensor, _ = handle_input(observations[view], scene, cup, view, bbox, self.config["handle"]["crop_size"])
                images.append(tensor); boxes.append(bbox); views.append(view)
        if not images:
            self.last_debug = debug
            return {"status": "NO_PICK", "reason": "Selected cup has no observed handle search region"}
        probabilities = self.handle(torch.stack(images).to(self.device)).softmax(1)
        prediction, handles = choose_handle(probabilities, views, boxes, observations, scene, cup, self.config["handle"], self.prior)
        if prediction["status"] == "PICK":
            prediction.update(pattern_probability=float(pattern[selected, PATTERNS.index(request["pattern"])]),
                              color_probability=float(color[selected, COLORS.index(request["color"])]))
        debug["handle_candidates"] = handles
        debug["stages"]["total_seconds"] = time.perf_counter()-started
        self.last_debug = debug
        return prediction
