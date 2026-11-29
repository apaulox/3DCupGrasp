"""Self-contained inference notebook; workspace execution links to the stage runner."""
import json


def make_notebook(source, result=None):
    def md(text): return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}
    def code(text, tagged=False): return {"cell_type": "code", "metadata": {"tags": ["cafe.inference"]} if tagged else {},
        "source": text.splitlines(keepends=True), "execution_count": None, "outputs": []}
    cells = [md("# Cafe Robot — CupGraph + ConvNeXt v1\n\n"
        "Separate experiment from the preserved SW baseline and `baseline_4view` / `improved_bev_v1`. "
        "Four-view public RGB-D cup proposals → geometric instance association → cup-level multiview "
        "color/pattern recognition → selected-cup handle segmentation → one measured grasp point.\n\n"
        "The executable pipeline uses stage-wise training. Its geometric proposal/crop/selection operations "
        "are not a jointly differentiable model. Every stage is logged and evaluated separately.\n"),
        md("## Standalone offline inference\n\nOnly the following tagged cell defines submission inference. "
           "It reads no labels, dataset paths, IDs, simulator state or external services. "
           "Pass the packaged checkpoint to Predictor(checkpoint, device='cpu').\n"),
        code(source, True),
        md("## Run the complete experiment from the original workspace\n\n"
           "Use the existing project `.venv` kernel. Each run saves config, source snapshot, environment, "
           "dataset hashes, stage metrics, checkpoints, public-input traces and evaluation results. "
           "RUN_PIPELINE=False leaves expensive work disabled when opening the notebook.\n"),
        code('import subprocess, sys\n'
             'PROJECT_DIR = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "dataset/index.json").is_file()), None)\n'
             'if PROJECT_DIR is None:\n    raise FileNotFoundError("Open this notebook from the original project workspace for training/evaluation")\n'
             'EXPERIMENT_DIR = PROJECT_DIR / "experiments/cupgraph_convnext_v1"\n'
             'RUN_PIPELINE = False\nif RUN_PIPELINE:\n'
             '    subprocess.run([sys.executable, str(EXPERIMENT_DIR / "run.py"), "all", "--project", str(PROJECT_DIR)], check=True)\n'),
        md("## Model and supervision\n\n"
           "ConvNeXt-Tiny ImageNet weights initialize a frozen crop feature extractor. TRAIN teaches "
           "per-view pattern and visibility heads plus a cup-level classifier over associated views. "
           "Local pattern loss excludes TRAIN views with pattern_region_visible=False; those views "
           "are not relabeled plain. A separate RGB/relative-geometry U-Net learns requested-cup "
           "body and handle parts on the geometrically matched crop. A weak grasp-height/radius-gap "
           "prior is derived only from valid TRAIN reference surfaces. VAL contributes no gradients.\n\n"
           "Known limitations: approximately circular upright bodies, imperfect geometric proposals, "
           "small/occluded printed patterns, possible view-quality errors, and no guarantee that a "
           "segmented handle surface produces a stable grasp. The controller and success criteria "
           "remain unchanged.\n"),
        md("## LLM usage record\n\nChatGPT/Codex assisted with architecture design, implementation, "
           "experiment isolation, code/config/environment logging, verification and analysis. "
           "The final report must state the actual experiments performed and measured outcomes.\n")]
    if result:
        text = "## Recorded run results\n\nSaved CLI experiment records; notebook execution counts have not been fabricated.\n\n"
        text += "```json\n"+json.dumps(result, ensure_ascii=False, indent=2)+"\n```\n"
        cells.append(md(text))
    for i, cell in enumerate(cells): cell["id"] = f"cupgraph-v1-{i:02d}"
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"name": "caferobotproject", "display_name": "Python (caferobotproject)", "language": "python"},
                         "language_info": {"name": "python", "version": "3.11.18"}}}
