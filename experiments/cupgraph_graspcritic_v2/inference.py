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


def legacy_choose_handle(probabilities, views, boxes, observations, scene, cup, config, prior):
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
        checkpoint = Path("weights/cupgraph_graspcritic_v2.pth") if checkpoint is None else Path(checkpoint)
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
        self.critic = saved.get("grasp_critic")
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
        prediction, handles = choose_handle(probabilities, views, boxes, observations, scene, cup, self.config["handle"], self.prior, self.critic)
        if prediction["status"] == "PICK":
            prediction.update(pattern_probability=float(pattern[selected, PATTERNS.index(request["pattern"])]),
                              color_probability=float(color[selected, COLORS.index(request["color"])]))
        debug["handle_candidates"] = handles
        debug["stages"]["total_seconds"] = time.perf_counter()-started
        self.last_debug = debug
        return prediction


# Sensor-only public pose conversion; no robot imports.
def unproject_pixels(uv, depth, camera):
    """Vectorized pixel + camera-z depth -> world coordinates (..., 3)."""
    uv = np.asarray(uv, dtype=float)
    depth = np.asarray(depth, dtype=float)
    if uv.shape[-1:] != (2,) or depth.shape != uv.shape[:-1]:
        raise ValueError('UV/depth shapes must be (...,2) and (...)')
    if not np.isfinite(uv).all() or not np.isfinite(depth).all() or (depth <= 0).any():
        raise ValueError('finite UV and positive depth required')
    rays = np.concatenate([uv, np.ones((*uv.shape[:-1], 1))], axis=-1)
    xyz_camera = (rays @ np.linalg.inv(camera['K']).T) * depth[..., None]
    transform = np.asarray(camera['camera_to_world'])
    return xyz_camera @ transform[:3, :3].T + transform[:3, 3]


def surface_at_pixel(observation, uv):
    """Use the nearest sensor pixel, not an interpolated foreground/background depth."""
    uv = np.asarray(uv, dtype=float)
    depth = observation['depth_m']
    if uv.shape != (2,) or not np.isfinite(uv).all():
        raise ValueError('UV must contain two finite coordinates')
    height, width = depth.shape
    if not (0 <= uv[0] <= width-1 and 0 <= uv[1] <= height-1):
        raise ValueError('predicted pixel is outside the image')
    u, v = np.rint(uv).astype(int)
    if not observation['depth_valid'][v, u] or not np.isfinite(depth[v, u]) or depth[v, u] <= 0:
        raise ValueError('predicted pixel has invalid depth')
    xyz = unproject_pixels(np.array([u, v]), np.asarray(depth[v, u]), observation['camera'])
    return xyz, (u, v)


def local_surface_normal(observation, uv, radius=2, neighbour_distance_m=.012):
    """Fit a small depth plane, rejecting neighbours across a depth discontinuity.

    SVD's last vector is the normal of the least-squares plane. The sign is
    ambiguous, so point it towards the camera. A tiny/degenerate patch falls back
    to the viewing direction, not to any simulator ground-truth normal.
    """
    xyz, (u, v) = surface_at_pixel(observation, uv)
    depth, valid = observation['depth_m'], observation['depth_valid']
    height, width = depth.shape
    yy, xx = np.mgrid[max(0, v-radius):min(height, v+radius+1),
                     max(0, u-radius):min(width, u+radius+1)]
    selected = valid[yy, xx] & np.isfinite(depth[yy, xx]) & (depth[yy, xx] > 0)
    pixels = np.column_stack([xx[selected], yy[selected]])
    points = unproject_pixels(pixels, depth[yy[selected], xx[selected]], observation['camera'])
    points = points[np.linalg.norm(points-xyz, axis=1) < neighbour_distance_m]
    toward_camera = np.asarray(observation['camera']['camera_to_world'])[:3, 3] - xyz
    normal = toward_camera
    if len(points) >= 4:
        _, singular, vectors = np.linalg.svd(points-points.mean(0), full_matrices=False)
        if singular[1] > 1e-6:
            normal = vectors[-1]
            if normal @ toward_camera < 0:
                normal = -normal
    return normal / np.linalg.norm(normal)


POLICY = {'rule': 'nearby_depth_circle', 'seed': 17, 'candidate_triples': 256,
          'sample_stride': 2, 'maximum_points': 640, 'radius_bounds_m': [.025, .075],
          'neighbour_radius_m': .14, 'surface_tolerance_m': .005,
          'minimum_support_points': 30, 'minimum_support_fraction': .15,
          'surface_offset_m': .004, 'fallback': 'fixed_vertical_yaw'}


def fit_circle_near_point(points, point, policy=POLICY):
    """Deterministic robust 2D circle fit; diagnostics do not certify a grasp."""
    points, point = np.asarray(points, float), np.asarray(point, float)
    if points.ndim != 2 or points.shape[1] != 2 or point.shape != (2,):
        raise ValueError('Expected Nx2 depth samples and a 2D surface point')
    if not np.isfinite(points).all() or not np.isfinite(point).all():
        raise ValueError('Finite public geometry required')
    if len(points) < policy['minimum_support_points']:
        return None
    # Repeated vertical observations should not dominate one camera column.
    _, unique = np.unique(np.round(points/.002).astype(np.int32), axis=0, return_index=True)
    points = points[np.sort(unique)]
    if len(points) < 12:
        return None
    if len(points) > policy['maximum_points']:
        points = points[np.linspace(0, len(points)-1, policy['maximum_points'], dtype=int)]
    rng = np.random.default_rng(policy['seed'])
    triples = np.array([rng.choice(len(points), 3, replace=False)
                        for _ in range(policy['candidate_triples'])])
    a, b, c = (points[triples[:, i]] for i in range(3))
    ab, ac = b-a, c-a
    determinant = 2*(ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0])
    valid = np.abs(determinant) > 1e-6
    ab, ac, a, determinant = ab[valid], ac[valid], a[valid], determinant[valid]
    if not len(a):
        return None
    qb, qc = (ab*ab).sum(1), (ac*ac).sum(1)
    centres = a+np.c_[(qb*ac[:, 1]-qc*ab[:, 1])/determinant,
                       (qc*ab[:, 0]-qb*ac[:, 0])/determinant]
    radii = np.linalg.norm(centres-a, axis=1)
    distance = np.linalg.norm(centres-point, axis=1)
    valid = ((radii >= policy['radius_bounds_m'][0]) & (radii <= policy['radius_bounds_m'][1])
             & (distance >= radii-.012) & (distance <= radii+.085))
    centres, radii, distance = centres[valid], radii[valid], distance[valid]
    if not len(centres):
        return None
    residual = np.abs(np.linalg.norm(points[None]-centres[:, None], axis=-1)-radii[:, None])
    inliers = residual <= policy['surface_tolerance_m']
    counts = inliers.sum(1)
    # Support dominates; the tiny tie term prefers the nearest plausible body.
    best = int(np.argmax(counts-.01*distance))
    minimum = max(12, int(np.ceil(len(points)*policy['minimum_support_fraction'])))
    if counts[best] < minimum:
        return None
    return {'centre_xy_m': centres[best].tolist(), 'radius_m': float(radii[best]),
            'support_points': int(counts[best]), 'sample_points': len(points),
            'mean_inlier_residual_m': float(residual[best, inliers[best]].mean())}


"""Diverse handle proposals and a TRAIN-outcome critic. Public inference only."""
import math

SELECTOR_VERSION = "cupgraph_graspcritic_v2"
PROPOSAL_CONFIG = {"per_view_candidates": 8, "min_separation_m": .004}
_CRITIC_ARRAY_CACHE = {}


def _sensor_cloud(observation):
    g = observation["geometry"]
    z, valid = np.asarray(g["depth_m"]), np.asarray(g["depth_valid"], bool)
    yy, xx = np.mgrid[0:z.shape[0]:2, 0:z.shape[1]:2]
    keep = valid[yy, xx] & np.isfinite(z[yy, xx]) & (z[yy, xx] > 0)
    return unproject_pixels(np.c_[xx[keep], yy[keep]], z[yy[keep], xx[keep]], g)


def candidate_command(observation, pixel, point, cloud=None):
    """Reproduce the shared PUBLIC depth-to-pose policy without importing robot code."""
    point = np.asarray(point, np.float64)
    g = observation["geometry"]
    packet = {"depth_m": g["depth_m"], "depth_valid": g["depth_valid"],
              "camera": {k:g[k] for k in ("K", "camera_to_world")}}
    normal = np.asarray(g["camera_to_world"], float)[:3, 3] - point
    normal /= max(float(np.linalg.norm(normal)), 1e-12)
    try:
        normal = local_surface_normal(packet, pixel)
    except ValueError:
        pass
    position = point - .004*normal
    cloud = _sensor_cloud(observation) if cloud is None else cloud
    selected = ((cloud[:,2] > .02) & (cloud[:,2] < .18)
                & (np.abs(cloud[:,2]-point[2]) < .065)
                & (np.linalg.norm(cloud[:,:2]-point[:2], axis=1) < POLICY["neighbour_radius_m"]))
    fit = fit_circle_near_point(cloud[selected,:2], point[:2])
    angle, raised, top, gap = math.pi, False, 0., 0.
    quaternion = [0., -1., 0., 0.]
    if fit is not None:
        radial = position[:2] - fit["centre_xy_m"]
        if np.linalg.norm(radial) >= .02:
            angle = math.atan2(radial[1],radial[0])
            quaternion = [math.sin(angle/2),-math.cos(angle/2),0.,0.]
        gap = float(np.linalg.norm(radial)-fit["radius_m"])
        if gap <= .0316158+.003:
            near = np.linalg.norm(cloud[:,:2]-fit["centre_xy_m"],axis=1) <= fit["radius_m"]+.008
            near &= (cloud[:,2] > .02) & (cloud[:,2] < .20)
            if int(near.sum()) >= 30:
                top = float(np.quantile(cloud[near,2],.99))
                original_z = float(position[2])
                target_z = max(original_z,min(original_z+.04,top-.0390378+.003))
                if target_z-original_z >= .010:
                    position[2] = target_z; raised = True
    command = {"position_world":position.tolist(),"quaternion_xyzw":quaternion,
               "opening_m":.08,"approach_distance_m":.16}
    return command, {"normal":normal,"fit":fit,"angle":angle,"raised":raised,"top":top,"gap":gap}


def candidate_features(observations, scene, cup, view, pixel, point, confidence, interior, score, command, pose):
    g = observations[view]["geometry"]
    camera = np.asarray(g["camera_to_world"],float)[:3,3]
    centre = np.asarray(cup["center_xy_m"])
    point = np.asarray(point,float); position = np.asarray(command["position_world"])
    relative = point[:2]-centre; radial = float(np.linalg.norm(relative))
    direction = relative/max(radial,1e-9)
    delta = camera-point; distance = float(np.linalg.norm(delta)); ray = delta/max(distance,1e-9)
    clearance = min([float(np.linalg.norm(point[:2]-c["center_xy_m"])-c["radius_m"])
                     for c in scene["cups"] if c["candidate_id"]!=cup["candidate_id"]] or [.5])
    fit = pose["fit"]
    fit_values = ([1.,*fit["centre_xy_m"],fit["radius_m"],fit["mean_inlier_residual_m"],
                   fit["support_points"]/max(fit["sample_points"],1)] if fit else [0.]*6)
    u,v = pixel; h,w = np.asarray(g["depth_m"]).shape
    patch = np.asarray(g["depth_m"])[max(0,v-2):v+3,max(0,u-2):u+3]
    good = np.asarray(g["depth_valid"])[max(0,v-2):v+3,max(0,u-2):u+3] & np.isfinite(patch) & (patch>0)
    values = [*point,*position,*pose["normal"],*centre,cup["radius_m"],*relative,radial,radial-cup["radius_m"],
              *direction,clearance,*camera,distance,*ray,u/max(w-1,1),v/max(h-1,1),
              confidence,interior,score,*fit_values,pose["gap"],float(pose["raised"]),
              position[2]-point[2],math.sin(pose["angle"]),math.cos(pose["angle"]),
              *command["quaternion_xyzw"][:2],pose["top"],float(good.mean()),
              float(np.std(patch[good])) if good.any() else 0.,
              *[float(view==x) for x in VIEWS]]
    features = np.asarray(values,np.float32)
    if not np.isfinite(features).all():raise ValueError("Non-finite public candidate features")
    return features.tolist()


def _diverse_indices(points, scores, count, separation):
    chosen = [int(np.argmax(scores))]
    # Cover several heights before farthest-point exploration of each measured surface.
    for low,high in [(.022,.045),(.045,.065),(.065,.09),(.09,.18)]:
        eligible = (points[:,2]>=low) & (points[:,2]<high)
        distance = np.linalg.norm(points[:,None]-points[chosen][None],axis=2).min(1)
        eligible &= distance>=separation
        if eligible.any():chosen.append(int(np.argmax(np.where(eligible,scores,-1))))
        if len(chosen)>=count:return chosen
    while len(chosen)<count:
        distance = np.linalg.norm(points[:,None]-points[chosen][None],axis=2).min(1)
        eligible = distance>=separation
        if not eligible.any():break
        utility = scores*np.minimum(distance/.015,1.)
        chosen.append(int(np.argmax(np.where(eligible,utility,-1))))
    return chosen


def generate_handle_candidates(probabilities, views, boxes, observations, scene, cup, config, prior, proposal=None):
    proposal = PROPOSAL_CONFIG if proposal is None else proposal
    candidates=[]
    for probability,view,bbox in zip(probabilities,views,boxes):
        x0,y0,x1,y1=bbox
        p=F.interpolate(probability[None].float(),size=(y1-y0,x1-x0),mode="bilinear",align_corners=False)[0,2]
        inside=F.avg_pool2d(p[None,None],5,stride=1,padding=2)[0,0]
        score=(p*inside.sqrt()).cpu().numpy(); confidence=p.cpu().numpy(); interior=inside.cpu().numpy()
        xyz,valid=scene["rasters"][view]; points=xyz[y0:y1,x0:x1]
        radial=np.linalg.norm(points[...,:2]-cup["center_xy_m"],axis=-1)
        keep=valid[y0:y1,x0:x1].copy() & (confidence>=config["min_probability"])
        keep &= ((points>=WORKSPACE_LOW+.006)&(points<=WORKSPACE_HIGH-.006)).all(-1)
        keep &= (points[...,2]>.022)&(points[...,2]<.18)
        keep &= (radial>cup["radius_m"]+config["radial_clearance_m"])&(radial<cup["radius_m"]+config["region_margin_m"])
        for other in scene["cups"]:
            if other["candidate_id"]!=cup["candidate_id"]:
                keep &= np.linalg.norm(points[...,:2]-other["center_xy_m"],axis=-1)>other["radius_m"]+.006
        if prior:
            zterm=((points[...,2]-prior["z_mean_m"])/prior["z_std_m"])**2
            gap=radial-cup["radius_m"]
            rterm=((gap-prior["gap_mean_m"])/prior["gap_std_m"])**2
            score *= .5+.5*np.exp(-.5*(zterm+rterm))
        vv,uu=np.nonzero(keep)
        if not len(uu):continue
        indices=_diverse_indices(points[vv,uu],score[vv,uu],proposal["per_view_candidates"],proposal["min_separation_m"])
        cloud=_sensor_cloud(observations[view]); g=observations[view]["geometry"]
        for rank,index in enumerate(indices):
            u,v=int(uu[index]),int(vv[index]); pixel=[u+x0,v+y0]
            point=pixel_to_world(np.asarray(pixel),np.asarray(g["depth_m"][pixel[1],pixel[0]]),g)
            command,pose=candidate_command(observations[view],pixel,point,cloud)
            features=candidate_features(observations,scene,cup,view,pixel,point,float(confidence[v,u]),
                float(interior[v,u]),float(score[v,u]),command,pose)
            candidates.append({"prediction":{"status":"PICK","selected_view":view,"pixel_uv":pixel,
                "world_xyz_m":point.tolist(),"candidate_id":cup["candidate_id"],"handle_probability":float(confidence[v,u])},
                "legacy_score":float(score[v,u]),"view_proposal_rank":rank,"features":features,"command":command})
    if candidates:
        legacy=max(range(len(candidates)),key=lambda i:candidates[i]["legacy_score"])
        for i,c in enumerate(candidates):c["is_legacy"]=i==legacy
    return candidates


def critic_probabilities(features, pack):
    x=np.asarray(features,np.float32)
    key=id(pack)
    if key not in _CRITIC_ARRAY_CACHE:
        arrays=[]
        for tree in pack["trees"]:
            arrays.append({k:(v.numpy() if torch.is_tensor(v) else np.asarray(v)) for k,v in tree.items()})
        _CRITIC_ARRAY_CACHE[key]=(pack,arrays)
    trees=_CRITIC_ARRAY_CACHE[key][1]
    if pack["kind"]=="extra_trees":
        result=np.zeros(len(x),np.float64)
        for tree in trees:
            nodes=np.zeros(len(x),np.int64)
            for _ in range(int(pack["max_depth"])+1):
                active=tree["feature"][nodes]>=0
                if not active.any():break
                rows=np.flatnonzero(active); n=nodes[rows]; f=tree["feature"][n]
                nodes[rows]=np.where(x[rows,f]<=tree["threshold"][n],tree["left"][n],tree["right"][n])
            result+=tree["probability"][nodes]
        return (result/len(trees)).astype(np.float32)
    raw=np.full(len(x),pack["bias"],np.float64)
    for tree in trees:
        nodes=np.zeros(len(x),np.int64)
        for _ in range(int(pack["max_depth"])+1):
            active=~tree["leaf"][nodes].astype(bool)
            if not active.any():break
            rows=np.flatnonzero(active);n=nodes[rows];f=tree["feature"][n]
            nodes[rows]=np.where(x[rows,f]<=tree["threshold"][n],tree["left"][n],tree["right"][n])
        raw+=tree["value"][nodes]
    return (1/(1+np.exp(-np.clip(raw,-60,60)))).astype(np.float32)


def rank_candidates(candidates,critic):
    legacy=next(i for i,c in enumerate(candidates) if c["is_legacy"])
    if critic is None:return legacy,np.zeros(len(candidates),np.float32)
    probabilities=critic_probabilities([c["features"] for c in candidates],critic)
    best=int(np.argmax(probabilities+np.asarray([c["legacy_score"] for c in candidates])*1e-5))
    rule=critic["selection_rule"]
    if (not rule.get("enabled",True) or probabilities[legacy]>=rule["legacy_safe_probability"]
        or probabilities[best]<rule["min_probability"]
        or probabilities[best]-probabilities[legacy]<rule["margin"]):best=legacy
    return best,probabilities


def choose_handle(probabilities, views, boxes, observations, scene, cup, config, prior, critic=None):
    proposal=critic.get('proposal_config',PROPOSAL_CONFIG) if critic is not None else PROPOSAL_CONFIG
    candidates=generate_handle_candidates(probabilities,views,boxes,observations,scene,cup,config,prior,proposal)
    if not candidates:
        return {"status":"NO_PICK","reason":"Selected cup has no valid handle surface candidate"},[]
    best,success=rank_candidates(candidates,critic)
    details=[{"view":c["prediction"]["selected_view"],"pixel_uv":c["prediction"]["pixel_uv"],
              "world_xyz_m":c["prediction"]["world_xyz_m"],"legacy_score":c["legacy_score"],
              "predicted_grasp_success":float(success[i]),"is_legacy":c["is_legacy"],"selected":i==best}
             for i,c in enumerate(candidates)]
    prediction=dict(candidates[best]["prediction"])
    prediction.update(selector_version=SELECTOR_VERSION,grasp_success_probability=float(success[best]),
                      legacy_handle_score=candidates[best]["legacy_score"])
    return prediction,details
