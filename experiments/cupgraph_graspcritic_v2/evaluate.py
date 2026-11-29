"""Frozen full-VAL comparison. VAL outcomes never update the critic."""
from pathlib import Path
import copy,hashlib,json,os,shutil,socket,subprocess,sys,tempfile,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];EXP=Path(__file__).resolve().parent
sys.path.append(str(ROOT))
from inference import Predictor,VIEWS,pixel_to_world
from run import load,save,log,sha
class TracedPredictor:
    def __init__(self,predictor,path):self.predictor,self.path,self.count=predictor,path,0
    def predict(self,observations,request):
        index=self.count;self.count+=1
        try:
            prediction=self.predictor.predict(observations,request)
            entry={'prediction_index':index,'request':request,'prediction':prediction,'debug':self.predictor.last_debug}
        except Exception as error:
            with self.path.open('a') as f:f.write(json.dumps({'prediction_index':index,'request':request,'error':type(error).__name__+': '+str(error)})+'\n')
            raise
        with self.path.open('a') as f:f.write(json.dumps(entry,allow_nan=False)+'\n')
        return prediction

def verify(run,checkpoint):
    run,checkpoint=Path(run).resolve(),Path(checkpoint).resolve()
    from common.catalog import samples
    from common.public_io import load_observations
    from common.interface import check_output_format
    row=samples(3,'val',ROOT/'dataset')[0];obs=load_observations(row,ROOT/'dataset')
    request={k:row['request'][k] for k in ['text','color','pattern']}
    source=(EXP/'inference.py').read_text()
    arrays={}
    for v,o in obs.items():
        arrays[v+'_rgb']=o['rgb']
        for k,a in o['geometry'].items():arrays[v+'_'+k]=a
    child=r'''
from pathlib import Path
import socket,json,hashlib
import numpy as np
import torch,torchvision
calls=[]
def deny(*args,**kwargs):calls.append(1);raise RuntimeError('Offline inference cannot access the network')
socket.socket=deny;socket.create_connection=deny;torch.hub.download_url_to_file=deny
torch.set_num_threads(4)
ns={'__name__':'isolated_graspcritic'}
exec(compile(Path('inference.py').read_text(),'inference.py','exec'),ns)
f=np.load('public_inputs.npz',allow_pickle=False)
obs={v:{'rgb':f[v+'_rgb'],'geometry':{k:f[v+'_'+k] for k in ['depth_m','depth_valid','K','camera_to_world']}} for v in ns['VIEWS']}
def digest():return hashlib.sha256(b''.join(obs[v]['rgb'].tobytes()+b''.join(obs[v]['geometry'][k].tobytes() for k in sorted(obs[v]['geometry'])) for v in ns['VIEWS'])).hexdigest()
before=digest();model=ns['Predictor'](device='cpu');request=json.loads(Path('request.json').read_text());p=model.predict(obs,request)
assert before==digest()
if p['status']=='PICK':
    v=p['selected_view'];u,y=p['pixel_uv'];g=obs[v]['geometry']
    np.testing.assert_allclose(p['world_xyz_m'],ns['pixel_to_world'](np.array([u,y]),np.asarray(g['depth_m'][y,u]),g),atol=1e-12)
    assert p['selector_version']=='cupgraph_graspcritic_v2'
try:model.predict({v:obs[v] for v in ns['VIEWS'][:-1]},request)
except ValueError:pass
else:raise AssertionError('Missing view accepted')
for v in ns['VIEWS']:obs[v]['geometry']['depth_valid'][:]=False
assert model.predict(obs,request)['status']=='NO_PICK'
assert not calls
Path('result.json').write_text(json.dumps({'prediction':p,'network_calls':len(calls),'exact_original_depth':True,'immutable_inputs':True,'invalid_depth_no_pick':True,'requires_four_views':True}))
'''
    with tempfile.TemporaryDirectory(prefix='graspcritic_offline_') as t:
        t=Path(t);(t/'weights').mkdir();(t/'inference.py').write_text(source);(t/'request.json').write_text(json.dumps(request));np.savez(t/'public_inputs.npz',**arrays)
        shutil.copy2(checkpoint,t/'weights/cupgraph_graspcritic_v2.pth')
        result=subprocess.run([sys.executable,'-I','-c',child],cwd=t,env={**os.environ,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True,timeout=150)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        report=load(t/'result.json')
    check_output_format(report['prediction'],obs)
    base=torch.load(ROOT/'weights/cupgraph_convnext_v1.pth',map_location='cpu',weights_only=True)
    newer=torch.load(checkpoint,map_location='cpu',weights_only=True)
    for section in ['recognizer','handle']:
        assert base[section].keys()==newer[section].keys()
        assert all(torch.equal(base[section][k],newer[section][k]) for k in base[section]),section
    assert newer['grasp_critic']['train_only'] is True
    report.update(frozen_recognizer_and_handle_bitwise_equal=True,critic_train_only=True)
    report.update(passed=True,checkpoint_sha256=sha(checkpoint),inference_sha256=hashlib.sha256(source.encode()).hexdigest())
    save(run/'verification.json',report);log('offline_verification_passed',**report)
    return report

def evaluate(run,checkpoint):
    run,checkpoint=Path(run).resolve(),Path(checkpoint).resolve()
    from common.validation import evaluate_predictions,evaluate_saved_picking
    torch.set_num_threads(4)
    model=Predictor(checkpoint,'cuda' if torch.cuda.is_available() else 'cpu')
    wrapper=TracedPredictor(model,run/'public_input_stage_traces.jsonl')
    prediction_dir,table=evaluate_predictions(wrapper,max_level=3,data_root=ROOT/'dataset',views=VIEWS,
        model_name='cupgraph_graspcritic_v2',output_root=run,checkpoint=checkpoint,use_wandb=False)
    save(run/'prediction_location.json',{'prediction_dir':str(prediction_dir)})
    log('full_val_predictions_complete',prediction_dir=str(prediction_dir))
    picking=evaluate_saved_picking(prediction_dir,data_root=ROOT/'dataset',robot_workers=8,use_wandb=False)
    pickdir=Path(picking.attrs['output']);new=load(pickdir/'summary.json')
    base=ROOT/'experiments/cupgraph_convnext_v1/runs/20261124_192136_918137_all'
    old_summary=load(base/'evaluation_summary.json')['picking_summary']
    old=load(base/'predictions_20261124_192145_265608/picking_20261124_192906_653522/records.json')['records']
    records=load(pickdir/'records.json')['records'];assert len(records)==len(old)==546
    pairs=[]
    for a,b in zip(old,records):
        assert a['sample_id']==b['sample_id']
        pairs.append({'sample_id':a['sample_id'],'level':a['level'],'v1_success':a['success'],'v2_success':b['success'],
            'v1_outcome':a['outcome'],'v2_outcome':b['outcome'],'v1_prediction':a['prediction'],'v2_prediction':b['prediction']})
    comparison=[]
    for level in ['L1','L2','L3','ALL']:
        group=[p for p in pairs if level=='ALL' or p['level']==level]
        comparison.append({'level':level,'requests':len(group),'v1_successes':sum(p['v1_success'] for p in group),
            'v2_successes':sum(p['v2_success'] for p in group),'gains':sum(not p['v1_success'] and p['v2_success'] for p in group),
            'regressions':sum(p['v1_success'] and not p['v2_success'] for p in group),
            'prediction_changes':sum(p['v1_prediction'].get('pixel_uv')!=p['v2_prediction'].get('pixel_uv') or p['v1_prediction'].get('selected_view')!=p['v2_prediction'].get('selected_view') for p in group)})
    old_traces=[json.loads(line) for line in (base/'public_input_stage_traces.jsonl').read_text().splitlines()]
    new_traces=[json.loads(line) for line in (run/'public_input_stage_traces.jsonl').read_text().splitlines()]
    assert len(old_traces)==len(new_traces)==546
    cup_changes=sum(a.get('debug',{}).get('selected_candidate')!=b.get('debug',{}).get('selected_candidate') for a,b in zip(old_traces,new_traces))
    acceptable=all(r['v2_successes']>=r['v1_successes'] for r in comparison) and new['successes']>old_summary['successes']
    report={'prediction_dir':str(prediction_dir),'picking_dir':str(pickdir),'checkpoint':str(checkpoint),
        'checkpoint_sha256':sha(checkpoint),'picking_summary':new,'comparison':comparison,
        'eligible_for_promotion':acceptable,'active_submission_modified':False,'val_used_for_training':False,'cup_selection_changes':cup_changes}
    save(run/'evaluation_summary.json',report);save(run/'paired_546_requests.json',pairs)
    import csv
    with (run/'paired_546_requests.csv').open('w',newline='') as f:
        keys=['sample_id','level','v1_success','v2_success','v1_outcome','v2_outcome'];w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows({k:p[k] for k in keys} for p in pairs)
    registry_path=ROOT/'experiments/registry.json';registry=load(registry_path)
    registry['experiments']['cupgraph_graspcritic_v2']={'directory':str(EXP.relative_to(ROOT)),'role':'TRAIN-outcome grasp ranking; recognition and segmentation frozen',
        'checkpoint':str(checkpoint.relative_to(ROOT)),'latest_run':str(run.relative_to(ROOT)),'status':'robot_evaluated',
        'successes':new['successes'],'requests':546,'promoted_to_default':False,'eligible_for_promotion':acceptable,
        'rollback_checkpoint':(ROOT/'backups/LATEST_PRE_GRASPCRITIC_V2.txt').read_text().strip()}
    save(registry_path,registry)
    log('evaluation_complete',**report)
    return report
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['verify','evaluate']);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    import run as experiment_run
    experiment_run.EVENT_LOG=a.run/'events.jsonl'
    checkpoint=a.run/'cupgraph_graspcritic_v2.pth'
    if a.stage=='verify':verify(a.run,checkpoint)
    else:evaluate(a.run,checkpoint)
