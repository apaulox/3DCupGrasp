"""One command for audit, training, smoke, prediction, robot evaluation and export."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Run:
    def __init__(self, project, config, command):
        self.project, self.config, self.command = project, config, command
        stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S_%f")
        self.path = ROOT/"runs"/(stamp+"_"+command)
        self.path.mkdir(parents=True, exist_ok=False)
        self.started = time.perf_counter()
        (self.path/"config.json").write_text(json.dumps(config, indent=2)+"\n")
        snapshot = self.path/"source"
        snapshot.mkdir()
        hashes = {}
        for file in ROOT.iterdir():
            if file.is_file() and file.suffix in (".py", ".json", ".md", ".txt"):
                shutil.copy2(file, snapshot/file.name)
                hashes[file.name] = sha(file)
        packages = {}
        for name in ("torch", "torchvision", "numpy", "Pillow", "pybullet", "pandas"):
            try: packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: packages[name] = None
        import torch
        environment = {"python": sys.version, "executable": sys.executable, "packages": packages,
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       "source_sha256": hashes, "dataset_indexes_sha256": {name: sha(project/"dataset"/name)
                         for name in ("index.json", "L1.json", "L2.json", "L3.json")}}
        (self.path/"environment.json").write_text(json.dumps(environment, indent=2)+"\n")
        self.event("start", {"run": str(self.path), "command": command})

    def event(self, event, data):
        record = {"time_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
                  "elapsed_seconds": time.perf_counter()-self.started, "event": event, **data}
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with (self.path/"events.jsonl").open("a") as stream: stream.write(line+"\n")
        with (self.path/"console.log").open("a") as stream: stream.write(line+"\n")
        print(line, flush=True)

    def check_existing(self):
        protected = json.loads((ROOT/"existing_project_hashes.json").read_text())
        changed = [name for name, expected in protected.items() if sha(self.project/name) != expected]
        if changed: raise RuntimeError("Existing project files changed: " + repr(changed))
        return len(protected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["audit", "train", "smoke", "evaluate", "export", "all"])
    parser.add_argument("--project", type=Path, default=ROOT.parents[1])
    parser.add_argument("--config", type=Path, default=ROOT/"config.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-robot", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    sys.path.append(str(project))
    config = json.loads(args.config.read_text())
    import torch
    torch.set_num_threads(4)
    run = Run(project, config, args.command)
    (run.path/"invocation.json").write_text(json.dumps({key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()}, indent=2)+"\n")
    run.check_existing()
    try:
        if args.command == "audit":
            from data import read_rows, audit_geometry
            rows = read_rows(project, args.split)
            if args.limit:
                # Balanced level coverage; no repartitioning or new split is created.
                groups = [[r for r in rows if r["level"] == level] for level in ("L1", "L2", "L3")]
                rows = [row for group in zip(*groups) for row in group][:args.limit]
            result = audit_geometry(project, config, rows, run.event)
            (run.path/"geometry_audit.json").write_text(json.dumps(result, indent=2)+"\n")
            run.event("audit_complete", {"summary": result["summary"]})
        checkpoint = args.checkpoint
        if args.command in ("train", "all") and checkpoint is None:
            from train import train_pipeline
            checkpoint = train_pipeline(project, ROOT, config, run)
        elif args.command == "all" and checkpoint is not None:
            run.event("reuse_trained_checkpoint", {"checkpoint": str(checkpoint), "sha256": sha(checkpoint)})
        if args.command in ("smoke", "all"):
            from verify import verify_pipeline
            result = verify_pipeline(project, ROOT, config, checkpoint, run)
            run.event("smoke_complete", result)
        if args.command in ("evaluate", "all"):
            from evaluate import evaluate_pipeline
            result = evaluate_pipeline(project, ROOT, checkpoint, run, robot=not args.skip_robot)
            run.event("evaluation_complete", result)
        if args.command in ("export", "all"):
            from export import export_pipeline
            result = export_pipeline(project, ROOT, checkpoint, run)
            run.event("export_complete", result)
        run.event("complete", {"existing_project_files_preserved": run.check_existing()})
    except Exception as error:
        run.event("failed", {"error": f"{type(error).__name__}: {error}"})
        raise


if __name__ == "__main__":
    main()
