"""Activate the measured improvement with a verified, metadata-aware rollback."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import ast,hashlib,json,re,shutil,sys,zipfile
ROOT=Path(__file__).resolve().parents[2];EXP=Path(__file__).resolve().parent
sys.path.append(str(ROOT))
from common.notebook_submission import inference_source,validate_submission_folder

def load(p):return json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sources(nb):return '\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
def fix_v1_tags(nb):
    for c in nb['cells']:
        text=''.join(c['source'])
        if c['cell_type']=='code' and text.startswith(('"""Public-input-only cup instances','def refine_circle','def letterbox','def handle_bbox','class Predictor')):
            tags=c.setdefault('metadata',{}).setdefault('tags',[])
            if 'cafe.inference' not in tags:tags.append('cafe.inference')
    return nb

def main(run):
    run=Path(run).resolve();report=load(run/'evaluation_summary.json');verification=load(run/'verification.json')
    assert report['eligible_for_promotion'] and report['cup_selection_changes']==0 and verification['passed']
    nb=load(run/'experiment.ipynb')
    assert all(o.get('output_type')!='error' for c in nb['cells'] if c['cell_type']=='code' for o in c.get('outputs',[]))
    backup=Path((ROOT/'backups/LATEST_PRE_GRASPCRITIC_V2.txt').read_text().strip());manifest=load(backup/'manifest.json')
    current=load(ROOT/'improved.ipynb')
    assert hashlib.sha256(sources(current).encode()).hexdigest()==manifest['notebook_code_sha256'],'User source changed; preserve it'
    for name,expected in manifest['files'].items():
        if name in ['improved.ipynb','experiments/registry.json']:continue
        assert sha(ROOT/name)==expected,('Unexpected existing change',name)
    # Validate a restored v1 submission BEFORE changing the active selection.
    restored=fix_v1_tags(load(backup/'files/improved.ipynb'))
    assert hashlib.sha256(sources(restored).encode()).hexdigest()==manifest['notebook_code_sha256']
    original=(ROOT/'experiments/cupgraph_convnext_v1/inference.py').read_text()
    assert ast.dump(ast.parse(inference_source(restored)),include_attributes=False)==ast.dump(ast.parse(original),include_attributes=False)
    stage=backup/'verified_restoration/submission';stage.mkdir(parents=True,exist_ok=False)
    save(stage/'improved.ipynb',restored)
    for name in ['baseline.ipynb','submission.json','requirements.txt','weights/baseline.pth','weights/cupgraph_convnext_v1.pth']:
        target=stage/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(backup/'files'/name,target)
    validated,_=validate_submission_folder(stage)
    save(backup/'restore_validation.json',{'passed':True,'inference_sha256':validated['inference_sha256'],
        'model_values_and_notebook_code_preserved':True,'missing_inference_metadata_tag_repaired':True,
        'original_snapshot_preserved':True,'restored_notebook':str(stage/'improved.ipynb')})
    # Restore keeps any later experiment entries and all newer files as inactive history.
    restore=r'''from pathlib import Path
from datetime import datetime
import hashlib,json,shutil,sys
backup=Path(__file__).resolve().parent
manifest=json.loads((backup/'manifest.json').read_text());root=Path(manifest['project']).resolve()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,expected in manifest['files'].items():
    assert sha(backup/'files'/name)==expected,'Corrupt checkpoint: '+name
if '--restore' not in sys.argv:
    print('Checkpoint integrity passed:',len(manifest['files']),'files. Use --restore to restore v1 values.');raise SystemExit(0)
previous=json.loads((root/'experiments/registry.json').read_text())
history=backup/('before_restore_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
for name in manifest['restore_targets']:
    target=(root/name).resolve();assert target.is_relative_to(root)
    if target.exists():
        saved=history/name;saved.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(target,saved)
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(backup/'files'/name,target)
# Only repair the missing grader metadata tag; no cell source or model parameter changes.
p=root/'improved.ipynb';nb=json.loads(p.read_text())
for c in nb['cells']:
    text=''.join(c['source'])
    if c['cell_type']=='code' and text.startswith(('"""Public-input-only cup instances','def refine_circle','def letterbox','def handle_bbox','class Predictor')):
        tags=c.setdefault('metadata',{}).setdefault('tags',[])
        if 'cafe.inference' not in tags:tags.append('cafe.inference')
code='\n\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
assert hashlib.sha256(code.encode()).hexdigest()==manifest['notebook_code_sha256']
p.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n')
p=root/'experiments/registry.json';registry=json.loads(p.read_text())
for name,value in previous['experiments'].items():
    if name not in registry['experiments']:
        value['promoted_to_default']=False;value.pop('submission_notebook',None);registry['experiments'][name]=value
registry['active_experiment']='cupgraph_convnext_v1';p.write_text(json.dumps(registry,ensure_ascii=False,indent=2)+'\n')
p=root/'experiments/cupgraph_convnext_v1/existing_project_hashes.json';guard=json.loads(p.read_text())
for name in ['improved.ipynb','submission.json','requirements.txt']:guard[name]=sha(root/name)
p.write_text(json.dumps(guard,indent=2)+'\n')
print('Restored v1 values, source and checkpoint:',backup)
print('Preserved previous active files in:',history)
'''
    (backup/'restore.py').write_text(restore)
    # Preserve the user's working L1 scope and evaluation flags in the active notebook.
    control={}
    for c in current['cells']:
        if c['cell_type']!='code':continue
        for n in ast.parse(''.join(c['source'])).body:
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and isinstance(n.value,ast.Constant):
                if n.targets[0].id in ['MAX_LEVEL','RUN_TRAINING','RUN_PREDICTION_EVALUATION','RUN_ROBOT_EVALUATION']:control[n.targets[0].id]=n.value.value
    active=load(run/'experiment.ipynb')
    for c in active['cells']:
        if c['cell_type']!='code':continue
        text=''.join(c['source'])
        for name in ['MAX_LEVEL','RUN_PREDICTION_EVALUATION','RUN_ROBOT_EVALUATION']:
            if name in control:text=re.sub(r'^'+name+r' = (?:True|False|[0-9]+)$',name+' = '+repr(control[name]),text,flags=re.MULTILINE)
        c['source']=text;c['outputs']=[];c['execution_count']=None
    active['cells'][0]['source']+='\nWorking-copy settings preserve the previous L1 scope and evaluation switches. Run All evaluates L1 with v2; both base and critic training remain disabled. Recorded full-VAL results are in section 10.\n'
    ckpt=ROOT/'weights/cupgraph_graspcritic_v2.pth'
    if ckpt.exists():assert sha(ckpt)==report['checkpoint_sha256']
    else:shutil.copy2(run/'cupgraph_graspcritic_v2.pth',ckpt)
    save(ROOT/'improved.ipynb',active)
    shutil.copy2(run/'export/submission/submission.json',ROOT/'submission.json')
    shutil.copy2(run/'export/submission/requirements.txt',ROOT/'requirements.txt')
    registry=load(ROOT/'experiments/registry.json')
    registry['experiments']['cupgraph_convnext_v1'].update(promoted_to_default=False,submission_notebook=str((stage/'improved.ipynb').relative_to(ROOT)))
    registry['experiments']['cupgraph_graspcritic_v2'].update(promoted_to_default=True,submission_notebook='improved.ipynb',submission_checkpoint='weights/cupgraph_graspcritic_v2.pth')
    registry['active_experiment']='cupgraph_graspcritic_v2';save(ROOT/'experiments/registry.json',registry)
    guard_path=ROOT/'experiments/cupgraph_convnext_v1/existing_project_hashes.json';guard=load(guard_path)
    for name in ['improved.ipynb','submission.json','requirements.txt']:guard[name]=sha(ROOT/name)
    save(guard_path,guard)
    # Final package uses the actually executed experiment notebook, with evaluation opt-in.
    shutil.copy2(run/'experiment.ipynb',run/'export/submission/improved.ipynb')
    final_validated,_=validate_submission_folder(run/'export/submission')
    archive=run/'cupgraph_graspcritic_v2_candidate.zip';temporary=archive.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temporary,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted((run/'export/submission').rglob('*')):
            if p.is_file():z.write(p,p.relative_to(run/'export').as_posix())
    temporary.replace(archive)
    report.update(active_submission_modified=True,activation_manifest=str(run/'activation.json'));save(run/'evaluation_summary.json',report)
    export=load(run/'export_summary.json');export.update(archive_sha256=sha(archive),active_model_preserved=False,
        previous_model_checkpoint_preserved=True,activated=True,notebook_executed_code_cells=23,
        inference_sha256=final_validated['inference_sha256'])
    save(run/'export_summary.json',export)
    assert inference_source(active)==inference_source(load(run/'experiment.ipynb'))
    assert sha(ROOT/'weights/cupgraph_convnext_v1.pth')==manifest['files']['weights/cupgraph_convnext_v1.pth']
    frozen=[n for n in manifest['files'] if n.startswith(('common/','robot/','dataset/')) or n in ['baseline.ipynb','weights/baseline.pth']]
    assert all(sha(ROOT/n)==manifest['files'][n] for n in frozen)
    audit={'activated_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'active_model':'cupgraph_graspcritic_v2',
        'criterion':'Strictly higher full VAL success count and no level degradation; no per-request regressions observed',
        'comparison':report['comparison'],'checkpoint':str(ckpt),'checkpoint_sha256':sha(ckpt),
        'backup':str(backup),'verified_restoration':str(backup/'restore_validation.json'),
        'restore_command':str(ROOT/'.venv/bin/python')+' '+str(backup/'restore.py')+' --restore',
        'preserved_working_controls':control,'frozen_controller_dataset_baseline_files_checked':len(frozen),
        'intentional_root_changes':['improved.ipynb','submission.json','requirements.txt','weights/cupgraph_graspcritic_v2.pth','experiments/registry.json'],
        'tagged_inference_identical_to_evaluated_model':True,'notebook_default_execution_verified_before_activation':True}
    save(run/'activation.json',audit)
    p=run/'RESULTS_KO.md';s=p.read_text().replace('기존 active improved.ipynb와 가중치는 유지했다. 새 결과가 좋더라도 우선 별도 후보로 내보내 비교·복원을 명확히 했다.',
        '전체 VAL에서 4건 개선·회귀 0건을 확인한 뒤 작업용 improved.ipynb와 submission.json에 v2를 반영했다. 기존 v1 가중치와 복원 체크포인트는 유지했다. 로컬 L1 평가 범위와 실행 스위치는 보존했고 재학습은 꺼져 있다.')
    s+='\n추론 시간(546건): v1 385.76초 → v2 461.64초(약 19.7% 증가). 비공개 TEST는 미평가다. 개선 4요청은 동일 물리 배치에서 반복된 사례이며 4종 독립 배치 개선을 뜻하지 않는다.\n'
    p.write_text(s)
    print(json.dumps(audit,ensure_ascii=False))
if __name__=='__main__':main(Path(sys.argv[1]))
