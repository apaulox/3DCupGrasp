"""Export an isolated notebook/package/report; active v1 submission stays intact."""
from pathlib import Path
import ast,copy,hashlib,json,shutil,sys,zipfile
import nbformat
ROOT=Path(__file__).resolve().parents[2];EXP=Path(__file__).resolve().parent
sys.path.append(str(ROOT))
from run import load,save,sha,log

def build_notebook(run,report):
    run=Path(run).resolve()
    template=ROOT/'runs/submission_notebook_review_20261124_212739_564159/export/submission/improved.ipynb'
    nb=load(template);source=(EXP/'inference.py').read_text()
    cuts=[0]+[source.index('def '+n) if n!='Predictor' else source.index('class Predictor') for n in ['refine_circle','letterbox','handle_bbox','Predictor']]+[len(source)]
    tagged=[c for c in nb['cells'] if c['cell_type']=='code' and 'cafe.inference' in c.get('metadata',{}).get('tags',[])]
    assert len(tagged)==5
    for cell,a,b in zip(tagged,cuts,cuts[1:]):cell['source']=source[a:b].strip()+'\n'
    for c in nb['cells']:
        if isinstance(c['source'],list):c['source']=''.join(c['source'])
        if c['cell_type']=='code':
            c['outputs']=[];c['execution_count']=None
            c['source']=c['source'].replace('MAX_LEVEL = 1','MAX_LEVEL = 3')
            c['source']=c['source'].replace('CHECKPOINT_PATH = PROJECT_DIR / "weights/cupgraph_convnext_v1.pth"',
                'CHECKPOINT_PATH = PROJECT_DIR / "weights/cupgraph_graspcritic_v2.pth"\nif not CHECKPOINT_PATH.is_file():\n    CHECKPOINT_PATH = PROJECT_DIR / '+repr(str((run/'cupgraph_graspcritic_v2.pth').relative_to(ROOT))))
            c['source']=c['source'].replace('RUN_PREDICTION_EVALUATION = True','RUN_PREDICTION_EVALUATION = False')
            c['source']=c['source'].replace('RUN_ROBOT_EVALUATION = True','RUN_ROBOT_EVALUATION = False')
            c['source']=c['source'].replace('RUN_TRAINING','RUN_BASE_TRAINING')
    nb['cells'][0]['source']='# Cafe Robot — CupGraph GraspCritic v2\n\nFour-view cup association, ConvNeXt recognition and HandleNet weights are frozen from v1. This experiment changes only diverse measured handle-surface proposals and the final grasp-success ranking.\n\nEach view contributes up to 8 candidates covering different heights and surface locations. A critic trained on fixed-TRAIN robot outcomes scores public RGB-D geometry and the depth-derived shared pose. A conservative rule retains the legacy candidate when evidence is insufficient. The common controller is unchanged.\n\nRun All reuses weights and executes one sample; full prediction/robot evaluation and training are opt-in.\n'
    nb['cells'][17]['source']='## 4. Frozen base-model training code (reference)\n\nThe base recognition and HandleNet are reused unchanged. RUN_BASE_TRAINING=False preserves that controlled comparison. The new critic reproduction cell below generates and runs its complete TRAIN pipeline from embedded source.\n'
    oldcells=nb['cells']
    modules={'inference.py':source,'run.py':(EXP/'run.py').read_text().replace("sys.path.insert(0,str(ROOT/'experiments/cupgraph_convnext_v1'))","sys.path.insert(0,str(EXP))"),
        'rollout_worker.py':(EXP/'rollout_worker.py').read_text(),'data.py':(ROOT/'experiments/cupgraph_convnext_v1/data.py').read_text()}
    repro='''# Full critic training sources are embedded; no pre-existing experiment scripts are needed.
RUN_CRITIC_TRAINING = False
if RUN_CRITIC_TRAINING:
    import subprocess
    generated = PROJECT_DIR / "experiments" / ("graspcritic_reproduce_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    generated.mkdir(parents=True, exist_ok=False)
    for filename, contents in EMBEDDED_TRAINING_SOURCES.items():
        (generated / filename).write_text(contents)
    frozen = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    frozen.pop("grasp_critic", None)
    frozen.pop("selector_version", None)
    (generated / "weights").mkdir()
    frozen_path = generated / "weights/frozen_base.pth"
    torch.save(frozen, frozen_path)
    reproduction_config = dict(CRITIC_EXPERIMENT_CONFIG)
    reproduction_config["base_checkpoint"] = str(frozen_path.relative_to(PROJECT_DIR))
    (generated / "config.json").write_text(json.dumps(reproduction_config, indent=2))
    subprocess.run([sys.executable, str(generated / "run.py"), "prepare"], cwd=PROJECT_DIR, check=True)
    new_run = Path((generated / "LATEST_RUN.txt").read_text().strip())
    for stage in ("rollouts", "fit"):
        subprocess.run([sys.executable, str(generated / "run.py"), stage, "--run", str(new_run)], cwd=PROJECT_DIR, check=True)
    print("New critic checkpoint:", new_run / "cupgraph_graspcritic_v2.pth")
else:
    print("Critic training skipped. Reusing the recorded trained checkpoint.")
'''
    cell={'cell_type':'code','metadata':{},'source':'EMBEDDED_TRAINING_SOURCES = '+repr(modules)+'\nCRITIC_EXPERIMENT_CONFIG = '+repr(load(EXP/'config.json'))+'\n'+repro,'execution_count':None,'outputs':[]}
    md={'cell_type':'markdown','metadata':{},'source':'### 4.4 Reproduce the TRAIN-outcome critic\n\nThis is expensive: first generate diverse candidates, then execute the fixed controller on TRAIN, then fit/calibrate the critic on TRAIN only. Install the supplied requirements before enabling it. The fixed TRAIN/VAL lists are preserved. Exact collision-scene signatures only remove duplicate TRAIN simulations; neither those signatures nor simulator state are predictive inputs. The frozen base is extracted from the packaged checkpoint, so no separate v1 checkpoint is required.\n'}
    nb['cells']=oldcells[:26]+[md,cell]+oldcells[26:]
    # Replace old historical tables/text with the actually completed comparison.
    for c in nb['cells']:
        if c['cell_type']=='markdown' and c['source'].startswith('## 10. 이미'):
            c['source']='## 10. Recorded v1/v2 full-VAL comparison\n\nThese are the saved completed robot results for this experiment, independent of the optional evaluation switches above.\n'
        if c['cell_type']=='code' and c['source'].startswith('RECORDED_COMPARISON ='):
            c['source']='RECORDED_V1_V2_COMPARISON = '+repr(report['comparison'])+'\ndisplay(pd.DataFrame(RECORDED_V1_V2_COMPARISON))\nprint("Recorded full-VAL robot successes:", '+repr(report['picking_summary']['successes'])+', "/ 546")\n'
    nb['cells'][-1]['source']='## Recorded evaluation and limitations\n\nThe comparison above comes from the saved full-VAL experiment, not from the one-sample notebook execution.\n\n'+json.dumps({'run':str(run.relative_to(ROOT)),'picking_dir':report['picking_dir'],'checkpoint_sha256':report['checkpoint_sha256'],'promoted_to_active_submission':False},ensure_ascii=False,indent=2)+'\n\nThe critic predicts outcomes from public geometry; it does not run physics, access labels, or inspect robot state during inference. Candidate sampling can still miss executable grasps. Recognition/geometric false proposals from v1 remain. TRAIN simulation outcomes depend on the fixed controller and may not generalize to a different robot/policy.\n\nLLM usage: ChatGPT/Codex assisted implementation, experiment isolation, candidate/feature design, training orchestration, offline verification and outcome comparison. Record the actual model/date and team review in the separate report.\n'
    for i,c in enumerate(nb['cells']):c['id']=f'graspcritic-v2-{i:03d}'
    nb['metadata']['cafe_submission']={'model':'cupgraph_graspcritic_v2','training_run':str(run.relative_to(ROOT)),'base_frozen':True}
    nbformat.validate(nbformat.from_dict(nb))
    from common.notebook_submission import inference_source
    extracted=inference_source(nb)
    assert ast.dump(ast.parse(extracted),include_attributes=False)==ast.dump(ast.parse(source),include_attributes=False)
    for c in nb['cells']:
        if c['cell_type']=='code':ast.parse(c['source'])
    return nb

def export(run):
    run=Path(run).resolve()
    report=load(run/'evaluation_summary.json');training=load(run/'critic_training_summary.json')
    notebook=build_notebook(run,report);nbpath=run/'experiment.ipynb';save(nbpath,notebook)
    stage=run/'export/submission';stage.mkdir(parents=True,exist_ok=False)
    for name in ['baseline.ipynb','weights/baseline.pth']:
        target=stage/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    shutil.copy2(nbpath,stage/'improved.ipynb');shutil.copy2(run/'cupgraph_graspcritic_v2.pth',stage/'weights/cupgraph_graspcritic_v2.pth')
    req=(ROOT/'requirements.txt').read_text()+'\n# Optional critic training dependencies; standalone inference does not import these.\nscikit-learn==1.5.2\nscipy==1.14.1\njoblib==1.4.2\nthreadpoolctl==3.5.0\n'
    (stage/'requirements.txt').write_text(req)
    save(stage/'submission.json',{'max_level':3,'baseline_checkpoint':'weights/baseline.pth','improved_checkpoint':'weights/cupgraph_graspcritic_v2.pth'})
    from common.notebook_submission import validate_submission_folder
    validated,_=validate_submission_folder(stage)
    archive=run/'cupgraph_graspcritic_v2_candidate.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(stage.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(stage.parent).as_posix())
    backup=Path((ROOT/'backups/LATEST_PRE_GRASPCRITIC_V2.txt').read_text().strip());manifest=load(backup/'manifest.json')
    changed=[n for n,h in manifest['files'].items() if n!='experiments/registry.json' and sha(ROOT/n)!=h]
    # Notebook outputs can be saved by the user; source/weights must remain identical.
    unexpected=[n for n in changed if n!='improved.ipynb']
    current=load(ROOT/'improved.ipynb');code='\n\n'.join(''.join(c['source']) for c in current['cells'] if c['cell_type']=='code')
    assert hashlib.sha256(code.encode()).hexdigest()==manifest['notebook_code_sha256']
    assert not unexpected,unexpected
    rows=report['comparison'];lines=['# CupGraph GraspCritic v2 결과','',
        '컵 검출·ConvNeXt 인식·HandleNet 가중치·공용 제어기는 고정하고 손잡이 후보 생성과 최종 순위 선택만 변경했다.','',
        '| Level | 요청 | 기존 v1 성공 | v2 성공 | 개선 | 회귀 |','|---|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['level']} | {r['requests']} | {r['v1_successes']} | {r['v2_successes']} | {r['gains']} | {r['regressions']} |")
    lines+=['',f"TRAIN 후보 수: {training['candidate_samples']}, 양성 {training['positive_labels']}, 음성 {training['negative_labels']}. 선택된 모델: {training['selected']['model']}.",
        '모델/선택 임계값은 TRAIN 내부의 물리 배치 단위 holdout으로 골랐으며, VAL 결과는 학습에 사용하지 않았다.',
        '기존 active improved.ipynb와 가중치는 유지했다. 새 결과가 좋더라도 우선 별도 후보로 내보내 비교·복원을 명확히 했다.',
        '',f'복원 지점: {backup}',f'복원 명령: {ROOT}/.venv/bin/python {backup}/restore.py --restore','',
        '세부 파일: evaluation_summary.json, paired_546_requests.csv/json, critic_training_summary.json, rollout_summary.json, verification.json, experiment.ipynb, export/submission/.','']
    (run/'RESULTS_KO.md').write_text('\n'.join(lines))
    result={'archive':str(archive),'archive_sha256':sha(archive),'notebook':str(nbpath),'submission_validation':'passed',
        'inference_sha256':validated['inference_sha256'],'active_model_preserved':True,'backup':str(backup),
        'non_output_protected_changes':unexpected,'notebook_source_preserved':True}
    save(run/'export_summary.json',result)
    registry=load(ROOT/'experiments/registry.json');registry['experiments']['cupgraph_graspcritic_v2'].update(notebook=str(nbpath.relative_to(ROOT)),candidate_zip=str(archive.relative_to(ROOT)),export_validation='passed')
    save(ROOT/'experiments/registry.json',registry);log('export_complete',**result)
    return result
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();export(a.run)
