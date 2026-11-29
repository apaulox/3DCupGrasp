"""Stage-wise supervised training on fixed TRAIN; VAL never contributes gradients."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from inference import (MODEL_VERSION, VIEWS, COLORS, PATTERNS, PatternRecognizer, HandleNet,
                       recognition_crop, handle_bbox, handle_input, pixel_to_world)
from data import read_rows, SceneCache, read_labels, match_target


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def pretrained_weights(experiment, config, run):
    spec = config["pretrained"]
    path = experiment/"weights/pretrained"/spec["filename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        run.event("pretrained_download", {"url": spec["url"], "destination": str(path)})
        torch.hub.download_url_to_file(spec["url"], str(path), hash_prefix=spec["hash_prefix"], progress=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith(spec["hash_prefix"]):
        raise ValueError("Pretrained checksum mismatch")
    run.event("pretrained_ready", {"path": str(path), "sha256": digest})
    return path


def prepare_split(project, config, split, recognizer, device, run):
    rows = read_rows(project, split)
    cache = SceneCache(project, config)
    directory = run.path/"prepared"/split
    directory.mkdir(parents=True, exist_ok=False)
    size = config["handle"]["crop_size"]
    max_samples = len(rows)*4
    inputs = np.lib.format.open_memmap(directory/"handle_inputs.npy", mode="w+", dtype=np.float16,
                                      shape=(max_samples, 8, size, size))
    labels = np.lib.format.open_memmap(directory/"handle_parts.npy", mode="w+", dtype=np.uint8,
                                      shape=(max_samples, size, size))
    features, colors, patterns, visible, present = [], [], [], [], []
    coverage, manifest, priors = [], [], []
    count = 0
    recognizer.eval()
    for index, row in enumerate(rows, 1):
        observations, scene = cache.get(row)
        parts, annotations = read_labels(project, row)
        cup, truth, error = match_target(scene, parts)
        coverage.append({"sample_id": row["sample_id"], "level": row["level"], "matched": cup is not None,
                         "nearest_center_error_m": error, "candidate_count": len(scene["cups"]),
                         "candidate": cup})
        if cup is not None and any(cup["views"][v]["present"] for v in VIEWS):
            crops = torch.stack([recognition_crop(observations[v], scene, cup, v, config["recognition"]["crop_size"]) for v in VIEWS])
            with torch.no_grad():
                features.append(recognizer.encode(crops.to(device)).cpu())
            colors.append(COLORS.index(row["request"]["color"]))
            patterns.append(PATTERNS.index(row["request"]["pattern"]))
            visible.append([bool(annotations[v]["pattern_region_visible"]) for v in VIEWS])
            present.append([cup["views"][v]["present"] for v in VIEWS])
            for view in VIEWS:
                bbox = handle_bbox(scene, cup, view, config["handle"]["region_margin_m"])
                if bbox is None or not (parts[view] > 0).any():
                    continue
                tensor, (ys, xs) = handle_input(observations[view], scene, cup, view, bbox, size)
                truth_parts = parts[view][np.ix_(ys, xs)]
                inputs[count] = tensor.numpy().astype(np.float16)
                labels[count] = truth_parts
                manifest.append({"sample_id": row["sample_id"], "view": view, "bbox": bbox,
                                 "candidate_id": cup["candidate_id"], "input_index": count,
                                 "handle_pixels": int((truth_parts == 2).sum())})
                count += 1
                annotation = annotations[view]
                if split == "train" and annotation["coordinate_loss_valid"] and annotation["reference_uv"] is not None:
                    uv = np.rint(annotation["reference_uv"]).astype(int)
                    g = observations[view]["geometry"]
                    if g["depth_valid"][uv[1], uv[0]] and parts[view][uv[1], uv[0]] == 2:
                        point = pixel_to_world(uv, np.asarray(g["depth_m"][uv[1], uv[0]]), g)
                        gap = float(np.linalg.norm(point[:2]-cup["center_xy_m"])-cup["radius_m"])
                        if .015 < point[2] < .18 and -.01 < gap < .09:
                            priors.append([float(point[2]), gap])
        if index % 25 == 0 or index == len(rows):
            inputs.flush(); labels.flush()
            run.event("prepare", {"split": split, "requests_done": index, "requests_total": len(rows),
                                  "matched": len(features), "handle_crops": count})
    inputs.flush(); labels.flush()
    del inputs, labels
    if not features or not count:
        raise ValueError("No usable public-geometry proposals for training/validation")
    pack = {"features": torch.stack(features), "color": torch.tensor(colors), "pattern": torch.tensor(patterns),
            "visible": torch.tensor(visible), "present": torch.tensor(present), "fixed_requests": len(rows)}
    torch.save(pack, directory/"recognition_features.pt")
    save_json(directory/"coverage.json", coverage)
    save_json(directory/"handle_manifest.json", manifest)
    save_json(directory/"metadata.json", {"fixed_requests": len(rows), "matched_requests": len(features),
        "handle_samples": count, "max_samples": max_samples, "crop_size": size,
        "geometry_recall": len(features)/len(rows), "labels_used_for": "TRAIN supervision" if split == "train" else "VAL diagnostics only"})
    return pack, directory, priors


def recognition_loss(output, pack, indices):
    color, pattern = pack["color"][indices], pack["pattern"][indices]
    present, visible = pack["present"][indices], pack["visible"][indices]
    loss = F.cross_entropy(output["pattern"], pattern) + .5*F.cross_entropy(output["color"], color)
    usable = present & visible
    if usable.any():
        target = pattern[:, None].expand_as(usable)
        loss = loss + .5*F.cross_entropy(output["view_pattern"][usable], target[usable])
    if present.any():
        target = color[:, None].expand_as(present)
        loss = loss + .25*F.cross_entropy(output["view_color"][present], target[present])
        loss = loss + .2*F.binary_cross_entropy_with_logits(output["visibility"][present], visible[present].float())
    return loss


@torch.no_grad()
def recognition_metrics(model, pack):
    model.eval()
    result = model.classify(pack["features"], pack["present"])
    pattern_ok = result["pattern"].argmax(1) == pack["pattern"]
    color_ok = result["color"].argmax(1) == pack["color"]
    visible = pack["present"] & pack["visible"]
    local_ok = result["view_pattern"].argmax(2) == pack["pattern"][:, None]
    return {"pattern_accuracy_detected": float(pattern_ok.float().mean()),
            "color_accuracy_detected": float(color_ok.float().mean()),
            "joint_accuracy_detected": float((pattern_ok & color_ok).float().mean()),
            "joint_correct_over_fixed_requests": int((pattern_ok & color_ok).sum())/pack["fixed_requests"],
            "visible_view_pattern_accuracy": float(local_ok[visible].float().mean()) if visible.any() else None,
            "detected_requests": len(pattern_ok), "fixed_requests": pack["fixed_requests"],
            "diagnostic": "GT identifies the candidate for this recognition diagnostic; full public-input selection is evaluated separately"}


def train_recognition(model, train_pack, val_pack, device, config, run):
    train_pack = {k: v.to(device) if torch.is_tensor(v) else v for k, v in train_pack.items()}
    val_pack = {k: v.to(device) if torch.is_tensor(v) else v for k, v in val_pack.items()}
    parameters = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], eta_min=config["learning_rate"]*.1)
    best, best_state = -1., None
    for epoch in range(1, config["epochs"]+1):
        model.train(); model.backbone.eval()
        permutation = torch.randperm(len(train_pack["features"]), device=device)
        total = 0.
        for indices in permutation.split(config["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            output = model.classify(train_pack["features"][indices], train_pack["present"][indices])
            loss = recognition_loss(output, train_pack, indices)
            loss.backward(); optimizer.step()
            total += float(loss.detach())*len(indices)
        metrics = recognition_metrics(model, val_pack)
        if metrics["joint_correct_over_fixed_requests"] > best:
            best = metrics["joint_correct_over_fixed_requests"]
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items() if not name.startswith("backbone.")}
            torch.save({"state_dict": best_state, "epoch": epoch, "metrics": metrics}, run.path/"recognition_head_best.pth")
        record = {"epoch": epoch, "train_loss": total/len(permutation), "val": metrics, "best_selection_score": best}
        with (run.path/"recognition_metrics.jsonl").open("a") as stream: stream.write(json.dumps(record)+"\n")
        if epoch == 1 or epoch % 5 == 0:
            run.event("recognition_epoch", record)
        scheduler.step()
    model.load_state_dict(best_state, strict=False)
    model.eval()
    return torch.load(run.path/"recognition_head_best.pth", map_location="cpu", weights_only=True)


class HandleDataset(Dataset):
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory/"metadata.json").read_text())
        self.inputs = self.labels = None

    def __len__(self):
        return self.metadata["handle_samples"]

    def __getitem__(self, index):
        if self.inputs is None:
            self.inputs = np.load(self.directory/"handle_inputs.npy", mmap_mode="r")
            self.labels = np.load(self.directory/"handle_parts.npy", mmap_mode="r")
        return torch.from_numpy(np.array(self.inputs[index], dtype=np.float32)), torch.from_numpy(np.array(self.labels[index], dtype=np.int64))


def handle_loss(logits, parts):
    logits = logits.float()
    ce = F.cross_entropy(logits, parts, weight=logits.new_tensor([1., 3., 12.]))
    probabilities = logits.softmax(1)
    dice_losses = []
    for p, y in ((probabilities[:, 1:].sum(1), (parts > 0).float()), (probabilities[:, 2], (parts == 2).float())):
        intersection = (p*y).sum((-2, -1))
        dice_losses.append(1-((2*intersection+1)/(p.sum((-2, -1))+y.sum((-2, -1))+1)).mean())
    return ce+sum(dice_losses)


@torch.no_grad()
def handle_metrics(model, loader, device):
    model.eval(); confusion = torch.zeros(3, 3, dtype=torch.int64, device=device)
    total_loss = count = 0
    for inputs, parts in loader:
        inputs, parts = inputs.to(device, non_blocking=True), parts.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inputs); loss = handle_loss(logits, parts)
        confusion += torch.bincount((3*parts+logits.argmax(1)).flatten(), minlength=9).reshape(3, 3)
        total_loss += float(loss)*len(inputs); count += len(inputs)
    c = confusion.cpu().numpy()
    hd = 2*c[2, 2]/max(c[2].sum()+c[:, 2].sum(), 1)
    td = 2*c[1:, 1:].sum()/max(c[1:].sum()+c[:, 1:].sum(), 1)
    return {"loss": total_loss/max(count, 1), "handle_dice": float(hd), "target_dice": float(td),
            "selection_score": float((hd+td)/2), "samples": count, "confusion": c.tolist(),
            "diagnostic": "conditional on detected GT-matched cup crops; not picking success"}


def train_handles(train_dir, val_dir, device, config, run):
    model = HandleNet(config["base_channels"]).to(device)
    common = {"batch_size": config["batch_size"], "num_workers": config["workers"],
              "pin_memory": device.type == "cuda", "persistent_workers": config["workers"] > 0}
    train_loader = DataLoader(HandleDataset(train_dir), shuffle=True, generator=torch.Generator().manual_seed(17), **common)
    val_loader = DataLoader(HandleDataset(val_dir), shuffle=False, **common)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"], eta_min=config["learning_rate"]*.1)
    best = -1.
    for epoch in range(1, config["epochs"]+1):
        started = time.perf_counter(); model.train(); total = count = 0
        for step, (inputs, parts) in enumerate(train_loader, 1):
            inputs, parts = inputs.to(device, non_blocking=True), parts.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(inputs); loss = handle_loss(logits, parts)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite handle loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            total += float(loss.detach())*len(inputs); count += len(inputs)
            if step % 50 == 0: run.event("handle_step", {"epoch": epoch, "step": step, "steps": len(train_loader), "train_loss": total/count})
        metrics = handle_metrics(model, val_loader, device)
        if metrics["selection_score"] > best:
            best = metrics["selection_score"]
            torch.save({"state_dict": {name: t.detach().cpu() for name, t in model.state_dict().items()},
                        "epoch": epoch, "metrics": metrics}, run.path/"handle_best.pth")
        record = {"epoch": epoch, "train_loss": total/count, "val": metrics, "seconds": time.perf_counter()-started}
        with (run.path/"handle_metrics.jsonl").open("a") as stream: stream.write(json.dumps(record)+"\n")
        run.event("handle_epoch", record); scheduler.step()
    saved = torch.load(run.path/"handle_best.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"]); model.eval()
    return model, saved


def train_pipeline(project, experiment, config, run):
    torch.manual_seed(config["seed"]); np.random.seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained = pretrained_weights(experiment, config, run)
    recognizer = PatternRecognizer(config["recognition"]["hidden_dim"]).to(device)
    state = torch.load(pretrained, map_location="cpu", weights_only=True)
    state = {key: value for key, value in state.items() if not key.startswith("classifier.2.")}
    incompatible = recognizer.backbone.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys: raise ValueError(str(incompatible))
    for parameter in recognizer.backbone.parameters(): parameter.requires_grad_(False)
    train_pack, train_dir, prior_samples = prepare_split(project, config, "train", recognizer, device, run)
    val_pack, val_dir, _ = prepare_split(project, config, "val", recognizer, device, run)
    if len(prior_samples) < 30: raise ValueError("Insufficient TRAIN reference samples for grasp prior")
    samples = np.asarray(prior_samples)
    median = np.median(samples, axis=0)
    mad = np.median(np.abs(samples-median), axis=0)*1.4826
    prior = {"z_mean_m": float(median[0]), "z_std_m": float(max(mad[0], .012)),
             "gap_mean_m": float(median[1]), "gap_std_m": float(max(mad[1], .008)),
             "train_reference_samples": len(samples)}
    save_json(run.path/"grasp_prior_train_only.json", prior)
    run.event("data_prepared", {"train_requests_detected": len(train_pack["features"]),
        "val_requests_detected": len(val_pack["features"]), "grasp_prior": prior})
    recognition_best = train_recognition(recognizer, train_pack, val_pack, device, config["recognition"], run)
    handle, handle_best = train_handles(train_dir, val_dir, device, config["handle"], run)
    checkpoint = run.path/"cupgraph_convnext_v1.pth"
    saved = {"model_version": MODEL_VERSION, "config": config,
             "recognizer": {key: t.detach().cpu() for key, t in recognizer.state_dict().items()},
             "handle": {key: t.detach().cpu() for key, t in handle.state_dict().items()},
             "grasp_prior": prior, "recognition_selected_epoch": recognition_best["epoch"],
             "recognition_val": recognition_best["metrics"], "handle_selected_epoch": handle_best["epoch"],
             "handle_val": handle_best["metrics"], "pretrained_sha256": hashlib.sha256(pretrained.read_bytes()).hexdigest()}
    torch.save(saved, checkpoint)
    save_json(run.path/"training_summary.json", {key: value for key, value in saved.items() if key not in ("recognizer", "handle")})
    run.event("training_complete", {"checkpoint": str(checkpoint), "recognition_val": recognition_best["metrics"],
                                   "handle_val": handle_best["metrics"]})
    return checkpoint
