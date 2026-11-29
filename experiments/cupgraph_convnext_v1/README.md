# CupGraph + ConvNeXt v1

This is an isolated experiment for the cafe robot project. It preserves the supplied
SW baseline and the previous four-view model (`baseline_4view` in the registry,
implementation ID `improved_bev_v1`). See `../registry.json` for the three identities.

The pipeline is:

1. Recover visible cup surfaces from the four public RGB-D observations.
2. Detect body circles in world XY and assign one runtime cup ID across cameras.
3. Crop each cup body in the original images. Frozen ImageNet ConvNeXt-Tiny features
   feed learned per-view pattern/visibility heads and a learned four-view cup classifier.
4. Select the cup matching the requested color and pattern.
5. Segment its body and handle with a separate crop model. Choose one measured
   handle surface with valid original depth inside the unchanged public workspace.

This is a complete execution pipeline with **stage-wise training**, not a claim that
RANSAC/cropping/selection are differentiable or that all modules train jointly.
Circle-based proposals assume approximately round upright cup bodies; the geometry
audit measures proposal recall before recognition and grasp performance are assessed.

## Environment and commands

Use the existing project `.venv`; do not create a second environment or change the
root requirements. From the project root:

```bash
.venv/bin/python experiments/cupgraph_convnext_v1/run.py audit --split train --limit 30
.venv/bin/python experiments/cupgraph_convnext_v1/run.py all
```

Each command creates a new directory in this experiment's `runs/`. Use a concrete
`--checkpoint` for `smoke`, `evaluate`, or `export` without training again.
`--skip-robot` skips only robot execution; full fixed VAL prediction remains available.

## What is recorded

Every run saves the exact config, Python/package/GPU information, dataset index
hashes, source snapshot and hashes, structured `events.jsonl`, and `console.log`.
Training saves coverage, per-stage metrics and checkpoints. Evaluation records each
cup's world center, linked views/crops, pattern and visibility scores, selected cup,
handle candidates and final measured 3D point. Prediction errors and NO_PICK stay in
the denominator. Reports identify whether a result is a geometry audit, supervised
crop-recognition diagnostic, full public-input prediction, or actual robot picking.

TRAIN and VAL request lists remain fixed. Only TRAIN labels contribute gradients or
the grasp-location prior. VAL labels are used for validation and post-hoc analysis.
Inference receives only RGB, depth, depth validity, calibration and requested
attributes. It never reads request/sample/scene IDs, masks, visibility GT, or references.
An invisible patterned face is not trained as plain: local pattern loss is gated by
the TRAIN visibility label and cup classification combines the associated views.

The initial pretrained ConvNeXt download occurs during training preparation. Export
contains complete trained weights, a self-contained `cafe.inference` notebook and
relative paths. Exported inference performs no download or login.

## Scope and evaluation

Root `improved.ipynb`, `weights/improved_bev_v1.pth`, baseline files, common/robot
code and existing run records are not overwritten. New exports live in the new run;
creating an export does not select it as the project's final submission.

The previous scores are SW baseline 281/546 and four-view v1 347/546. New scores
must be measured; geometry association and pretrained classification are hypotheses
for improvement, not guaranteed gains. The final report and final submission remain
separate tasks.

Backbone reference: https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.convnext_tiny.html
