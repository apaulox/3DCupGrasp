"""Verify and activate the measured 525/546 CLIP + top-score package."""
import ast
import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
RUN = EXP / "runs/20261130_202613_573950"
BACKBONE = ROOT / "experiments/cupgraph_graspcritic_v2/inference.py"
CLIP_CROPS = ROOT / "experiments/cupgraph_foundation/inference.py"
DEPENDENCIES = ROOT / "experiments/cupgraph_foundation/deps"
BASE_WEIGHT = ROOT / "weights/cupgraph_graspcritic_v2.pth"
CLIP_WEIGHT = ROOT / "experiments/cupgraph_foundation/weights/ViT-B-32.pt"
ACTIVE_WEIGHT = "weights/cupgraph_clip_top_graspcritic.pth"
ACTIVE_POLICY = "weights/cupgraph_clip_top_policy.json"
ACTIVE_CLIP = "weights/cupgraph_clip_vit_b32.pt"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def standalone():
    v2 = BACKBONE.read_text()
    crops = CLIP_CROPS.read_text()
    extract = []
    for n in ast.parse(crops).body:
        if (isinstance(n, ast.FunctionDef) and n.name == "clip_crop") or (
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PATTERN_DESCRIPTIONS" for t in n.targets)):
            extract.append(ast.get_source_segment(crops, n))
    assert len(extract) == 2
    own = (EXP / "inference.py").read_text()
    lines = own.splitlines(keepends=True)
    imports = [n for n in ast.parse(own).body if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("experiments.")]
    for n in reversed(imports):
        del lines[n.lineno-1:n.end_lineno]
    own = "".join(lines)
    start = own.index("EXP = Path(__file__)")
    end = own.index("\n\n\nclass ClipPatterns", start)
    own = own[:start] + "DEFAULT_CHECKPOINT = Path(" + repr(ACTIVE_WEIGHT) + ")\n" + own[end:]
    start = own.index('        package_dir = str(FOUNDATION')
    end = own.index('        import clip', start)
    own = own[:start] + own[end:]
    start = own.index('        super().__init__(DEFAULT_CHECKPOINT')
    end = own.index('\n    @torch.inference_mode()', start)
    own = own[:start] + '''        checkpoint = DEFAULT_CHECKPOINT if checkpoint is None else Path(checkpoint)
        super().__init__(checkpoint, device)
        assets = checkpoint.parent
        policy_file = assets / "cupgraph_clip_top_policy.json" if policy_path is None else Path(policy_path)
        saved = json.loads(policy_file.read_text(encoding="utf-8"))
        self.rerank_config = saved["config"]
        self.policy = saved["selection"]
        self.clip_model = ClipPatterns(self.device, assets / "cupgraph_clip_vit_b32.pt")
        self.grasp_modes = ("gated", "ungated")

''' + own[end:]
    old = "        return prediction"
    assert own.endswith(old + "\n") or own.endswith(old + "\n\n")
    own = own.rstrip().removesuffix(old) + '        return variants.get("ungated", prediction)\n'
    source = v2.rstrip() + "\n\nV2 = Predictor\n\n" + "\n\n".join(extract) + "\n\n" + own
    compile(source, "cafe.inference", "exec")
    return source


def build_notebook(source):
    original = read(ROOT / "improved.ipynb")
    # Keep the course notebook conventions and separate evaluation toggles.
    def md(s):
        return {"cell_type":"markdown","metadata":{},"source":s}
    def code(s, tags=None):
        return {"cell_type":"code","metadata":{"tags":tags} if tags else {},
                "execution_count":None,"outputs":[],"source":s}
    cells = [
        md("# Cafe Robot — CupGraph + CLIP + GraspCritic\n\n"
           "네 시점 RGB-D로 컵을 연결하고 ConvNeXt가 색과 무늬를 판별합니다. 같은 색 후보가 경합하면 "
           "CLIP으로 재비교합니다. HandleNet으로 손잡이를 찾고 GraspCritic 최고 점수 픽셀을 선택합니다. "
           "고정 VAL에서 525/546건(96.15%)을 성공한 구성입니다."),
        md("## 1. 작업 경로 및 설정"),
        code('''from pathlib import Path
import os, sys, json
import torch
PROJECT_DIR = Path.cwd().resolve()
DATA_DIR = PROJECT_DIR / "dataset"
CHECKPOINT_PATH = PROJECT_DIR / "weights/cupgraph_clip_top_graspcritic.pth"
MAX_LEVEL = 3
RUN_PREDICTION_EVALUATION = False
RUN_ROBOT_EVALUATION = False
PREDICTIONS_DIR = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)
# In the original WSL development folder CLIP is installed in the experiment-local directory.
local_clip_deps = PROJECT_DIR / "experiments" / "cupgraph_foundation" / "deps"
if local_clip_deps.is_dir():
    sys.path.insert(0, str(local_clip_deps))
'''),
        md("## 2. 독립 추론 정의"),
        code(source, ["cafe.inference"]),
        md("## 3. 한 요청과 단계별 결과"),
        code('''from common.catalog import samples
from common.public_io import load_observations
SAMPLE_ID = "scene129/request03"
row = next(r for r in samples(MAX_LEVEL, "val", DATA_DIR) if r["sample_id"] == SAMPLE_ID)
obs = load_observations(row, DATA_DIR)
request = {k: row["request"][k] for k in ("text", "color", "pattern")}
predictor = Predictor(checkpoint=CHECKPOINT_PATH, device=DEVICE)
prediction = predictor.predict(obs, request)
print(request["text"])
print(json.dumps(prediction, indent=2))
print({k: predictor.last_debug[k] for k in
       ("original_candidate", "color_candidate", "clip_called", "selected_candidate")})
'''),
        md("## 4. 공용 VAL 평가\n\n평가 스위치를 모두 켜면 예측과 로봇 시뮬레이션을 실행합니다."),
        code('''from common.validation import evaluate_predictions, evaluate_saved_picking
if RUN_PREDICTION_EVALUATION:
    PREDICTIONS_DIR, prediction_table = evaluate_predictions(
        predictor, max_level=MAX_LEVEL, data_root=DATA_DIR, views=VIEWS,
        model_name="cupgraph_clip_top_graspcritic", output_root=PROJECT_DIR / "runs",
        checkpoint=CHECKPOINT_PATH,
    )
    display(prediction_table)
if RUN_ROBOT_EVALUATION:
    if PREDICTIONS_DIR is None:
        raise ValueError("Enable prediction evaluation or provide a saved prediction folder.")
    display(evaluate_saved_picking(PREDICTIONS_DIR, data_root=DATA_DIR, robot_workers=8))
'''),
        md("## 5. 저장된 측정 결과\n\n| 구간 | 성공 / 요청 |\n|---|---:|\n"
           "| L1 | 271 / 280 |\n| L2 | 206 / 216 |\n| L3 | 48 / 50 |\n| 전체 | 525 / 546 |\n"),
    ]
    for i,c in enumerate(cells):
        c["id"]=f"cupgraph-active-{i+1:02d}"
    return {"cells":cells,"metadata":original["metadata"],"nbformat":4,"nbformat_minor":5}


def smoke(stage):
    # Load only tagged source and local weight assets in an isolated working directory.
    command = r'''
import json,socket,sys
from pathlib import Path
import numpy as np,torch,torchvision
sys.path.insert(0,sys.argv[1])
torch.set_num_threads(4)
def deny(*a,**kw):
    raise RuntimeError("network denied")
socket.socket.connect = deny
socket.create_connection = deny
nb = json.loads(Path("improved.ipynb").read_text())
scope = {}
for cell in nb["cells"]:
    if cell["cell_type"]=="code" and "cafe.inference" in cell["metadata"].get("tags",[]):
        exec(cell["source"],scope)
model = scope["Predictor"](device="cpu")
cases = json.loads(Path("examples.json").read_text())
for i,case in enumerate(cases):
    values = np.load(f"smoke{i}.npz",allow_pickle=False)
    obs = {v:{"rgb":values[v+"_rgb"],"geometry":
           {k: values[v+"_"+k] for k in ("K","camera_to_world","depth_m","depth_valid")}} for v in scope["VIEWS"]}
    result = model.predict(obs,case["request"])
    expected = case["prediction"]
    assert result["status"]==expected["status"]
    assert result.get("candidate_id")==expected.get("candidate_id")
    if result["status"]=="PICK":
        assert result["selected_view"]==expected["selected_view"] and result["pixel_uv"]==expected["pixel_uv"],case["sample"]
        np.testing.assert_allclose(result["world_xyz_m"],expected["world_xyz_m"],atol=1e-12,rtol=0)
print("Passed tagged offline inference on both corrected and unchanged examples.")
'''
    import numpy as np
    from common.catalog import samples
    from common.public_io import load_observations
    report = read(RUN / "evaluation_summary.json")
    records = {x["sample_id"]:x for x in read(Path(report["picking_dirs"]["ungated"])/"records.json")["records"]}
    rows = {row["sample_id"]:row for row in samples(3,"val",ROOT/"dataset")}
    examples = []
    with tempfile.TemporaryDirectory(prefix="clip_top_verify_") as tmp:
        tmp=Path(tmp)
        shutil.copy2(stage/"improved.ipynb",tmp/"improved.ipynb")
        (tmp/"weights").symlink_to(stage/"weights",target_is_directory=True)
        for i,sid in enumerate(("scene001/request01","scene129/request03","scene152/request03","scene240/request02")):
            row=rows[sid]
            obs=load_observations(row,ROOT/"dataset")
            arrays={}
            for view,item in obs.items():
                arrays[view+"_rgb"]=item["rgb"]
                arrays.update({view+"_"+k:a for k,a in item["geometry"].items()})
            np.savez(tmp/f"smoke{i}.npz",**arrays)
            examples.append({"sample":sid,"request":row["request"],"prediction":records[sid]["prediction"]})
        save(tmp/"examples.json",examples)
        process=subprocess.run([sys.executable,"-I","-c",command,str(DEPENDENCIES)],cwd=tmp,
                               text=True,capture_output=True,timeout=120)
        if process.returncode:
            raise RuntimeError(process.stdout+process.stderr)
    print(process.stdout.strip(),flush=True)
    save(stage.parent/"activation_verification.json",{"passed":True,"offline":True,"tagged_cells_only":True,
          "verified_pick_count":len(examples),"samples":[e["sample"] for e in examples]})


def activate():
    report = read(RUN / "evaluation_summary.json")["comparison"][-1]
    assert report["clip_v2_ungated"]==525 and report["clip_v2_ungated_regressions_vs_v2"]==0
    config_hash = read(RUN/"checkpoint_sha256.json")
    assert sha(BASE_WEIGHT)==config_hash["base_checkpoint"] and sha(CLIP_WEIGHT)==config_hash["clip_checkpoint"]
    stage=RUN/"submission_ready"; (stage/"weights").mkdir(parents=True,exist_ok=True)
    save(stage/"improved.ipynb",build_notebook(standalone()))
    config=read(ROOT/"submission.json");config.update(max_level=3,improved_checkpoint=ACTIVE_WEIGHT)
    save(stage/"submission.json",config)
    requirements=(ROOT/"requirements.txt").read_text()
    revision=read(ROOT/"experiments/cupgraph_foundation/assets.json")["clip_revision"]
    caret=f"\n# CLIP import for the installed runtime\nclip @ git+https://github.com/openai/CLIP.git@{revision}\nftfy==6.3.1\nregex\n"
    if "github.com/openai/CLIP.git" not in requirements:requirements+=caret
    (stage/"requirements.txt").write_text(requirements)
    copied={ACTIVE_WEIGHT:BASE_WEIGHT,ACTIVE_POLICY:RUN/"policy.json",ACTIVE_CLIP:CLIP_WEIGHT}
    for name,source in copied.items():
        shutil.copy2(source,stage/name)
        assert sha(stage/name)==sha(source)
    smoke(stage)
    registry=read(ROOT/"experiments/registry.json")
    if registry["active_experiment"]=="cupgraph_clip_graspcritic":
        print("Active model already points to this experiment.",flush=True)
        return
    backup=ROOT/"backups"/("before_clip_top_"+datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S_%f"))
    backup.mkdir()
    names=["improved.ipynb","submission.json","requirements.txt","experiments/registry.json"]
    for name in names:
        (backup/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,backup/name)
    save(backup/"manifest.json",{"previous_active_experiment":registry["active_experiment"],
          "files":{name:sha(backup/name) for name in names}})
    for name in ("improved.ipynb","submission.json","requirements.txt",*copied):
        destination=ROOT/name
        temporary=destination.with_suffix(destination.suffix+".next")
        shutil.copy2(stage/name,temporary)
        temporary.replace(destination)
    for candidate in registry["experiments"].values():
        if "promoted_to_default" in candidate:candidate["promoted_to_default"]=False
    item=registry["experiments"]["cupgraph_clip_graspcritic"]
    item.update(promoted_to_default=True,submission_notebook="improved.ipynb",submission_checkpoint=ACTIVE_WEIGHT,
                active_grasp_policy="highest_critic_score",active_successes=525,rollback_checkpoint=str(backup))
    registry["active_experiment"]="cupgraph_clip_graspcritic"
    save(ROOT/"experiments/registry.json",registry)
    save(RUN/"activation.json",{"active":True,"successes":525,"requests":546,"previous_v2_backup":str(backup),
          "files":{n:sha(ROOT/n) for n in ("improved.ipynb","submission.json","requirements.txt",*copied)}})
    print("ACTIVATED clip top-score model; previous V2 backup:",backup,flush=True)


if __name__=="__main__":
    activate()

