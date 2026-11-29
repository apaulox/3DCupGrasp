"""Export a separate candidate without replacing the project's selected improved model."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
from notebook import make_notebook


def export_pipeline(project, experiment, checkpoint, run):
    if checkpoint is None: raise ValueError("Provide a trained checkpoint")
    sys.path.insert(0, str(project))
    from common.notebook_submission import validate_submission_folder
    evaluation = json.loads((run.path/"evaluation_summary.json").read_text()) if (run.path/"evaluation_summary.json").exists() else None
    result = {"experiment_id": "cupgraph_convnext_v1", "checkpoint": str(checkpoint)}
    if evaluation:
        result["stage_diagnostics"] = evaluation["stage_diagnostics"]
        result["comparison"] = evaluation.get("comparison")
        result["picking_by_level"] = evaluation.get("picking_summary", {}).get("by_level")
    notebook = make_notebook((experiment/"inference.py").read_text(), result)
    notebook_path = run.path/"experiment.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+"\n")
    workspace_notebook = experiment/"experiment.ipynb"
    if not workspace_notebook.exists():
        shutil.copy2(notebook_path, workspace_notebook)
    import nbformat
    nbformat.validate(nbformat.read(notebook_path, as_version=4))
    stage = run.path/"export/submission"
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copy2(project/"baseline.ipynb", stage/"baseline.ipynb")
    shutil.copy2(notebook_path, stage/"improved.ipynb")
    shutil.copy2(experiment/"requirements.txt", stage/"requirements.txt")
    (stage/"weights").mkdir()
    shutil.copy2(project/"weights/baseline.pth", stage/"weights/baseline.pth")
    shutil.copy2(checkpoint, stage/"weights/cupgraph_convnext_v1.pth")
    (stage/"submission.json").write_text(json.dumps({"max_level": 3, "baseline_checkpoint": "weights/baseline.pth",
        "improved_checkpoint": "weights/cupgraph_convnext_v1.pth"}, indent=2)+"\n")
    validated, _ = validate_submission_folder(stage)
    archive = run.path/"cupgraph_convnext_v1_candidate.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as zip_file:
        for file in sorted(stage.rglob("*")):
            if file.is_file(): zip_file.write(file, file.relative_to(stage.parent).as_posix())
    result.update(archive=str(archive), archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  notebook=str(notebook_path), validation="passed", inference_sha256=validated["inference_sha256"])
    registry_path = experiment.parent/"registry.json"
    registry = json.loads(registry_path.read_text())
    registry["experiments"]["cupgraph_convnext_v1"].update(
        notebook=str(notebook_path.relative_to(project)), candidate_zip=str(archive.relative_to(project)),
        promoted_to_default=False)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2)+"\n")
    (run.path/"export_summary.json").write_text(json.dumps(result, indent=2)+"\n")
    return result
