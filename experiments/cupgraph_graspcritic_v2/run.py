"""Prepare TRAIN candidates, collect fixed-controller outcomes, fit critic, evaluate."""
import argparse,hashlib,json,os,shutil,sys,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2]
EXP=Path(__file__).resolve().parent
if str(ROOT) not in sys.path:sys.path.append(str(ROOT))
def load(p):return json.loads(Path(p).read_text())
def save(p,d):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
EVENT_LOG=None
def log(event,**data):
    line=json.dumps({'time_kst':datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),'event':event,**data},ensure_ascii=False)
    if EVENT_LOG is not None:
        with Path(EVENT_LOG).open('a') as f:f.write(line+'\n')
    print(line,flush=True)


def create_run():
    run=EXP/'runs'/datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True,exist_ok=False)
    save(run/'config.json',load(EXP/'config.json'))
    (run/'source').mkdir()
    for p in EXP.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.md']:shutil.copy2(p,run/'source'/p.name)
    save(run/'source_sha256.json',{p.name:sha(p) for p in (run/'source').iterdir()})
    save(run/'dataset_indexes_sha256.json',{n:sha(ROOT/'dataset'/n) for n in ['index.json','L1.json','L2.json','L3.json']})
    import importlib.metadata
    save(run/'environment.json',{'python':sys.version,'executable':sys.executable,'packages':{n:importlib.metadata.version(n) for n in ['torch','torchvision','numpy','Pillow','pybullet']},'backup':(ROOT/'backups/LATEST_PRE_GRASPCRITIC_V2.txt').read_text().strip()})
    (EXP/'LATEST_RUN.txt').write_text(str(run)+'\n')
    return run

def train_groups():
    plan=load(ROOT/'robot_world/instructor/plan.json');rows=[]
    for l in (1,2,3):rows+=load(ROOT/'dataset'/f'L{l}.json')['splits']['train']
    if len(rows)!=1050 or any(r['split']!='train' for r in rows):raise ValueError('Fixed TRAIN changed')
    groups={}
    for row in sorted(rows,key=lambda r:r['sample_id']):
        scene=load(ROOT/'robot_world/instructor'/row['scene_id']/'scene.json')
        target=next(c for c in scene['cups'] if (c['body_color'],c['pattern'])==(row['request']['color'],row['request']['pattern']))
        physics={'robot':scene['robot'],'cups':[{'xy':c['xy'],'yaw':c['yaw'],
            'height':plan['assets'][str(c['asset_id'])]['height_m'],
            'collision':plan['assets'][str(c['asset_id'])]['files']['collision']['sha256']} for c in scene['cups']],
            'target':target['instance_id']}
        key=hashlib.sha256(json.dumps(physics,sort_keys=True).encode()).hexdigest()
        if key not in groups:groups[key]={'group':key,'representative':row,'members':[]}
        groups[key]['members'].append(row['sample_id'])
    return [groups[k] for k in sorted(groups)]


def prepare(run,limit=None):
    import numpy as np
    import torch
    from inference import Predictor,build_scene,handle_bbox,handle_input,generate_handle_candidates,legacy_choose_handle
    sys.path.insert(0,str(ROOT/'experiments/cupgraph_convnext_v1'))
    from data import load_public_observations,read_labels,match_target
    from robot.adapter import command_from_prediction
    torch.set_num_threads(4)
    groups=train_groups();save(run/'train_groups.json',groups)
    selected=groups[:limit] if limit else groups
    model=Predictor(ROOT/load(EXP/'config.json')['base_checkpoint'],'cuda' if torch.cuda.is_available() else 'cpu')
    baseconfig=model.config; completed=0; total_candidates=0
    experiment_config=load(run/'config.json')
    proposal={'per_view_candidates':experiment_config['per_view_candidates'],'min_separation_m':experiment_config['min_candidate_separation_m']}
    for group in selected:
        case_path=run/'cases'/(group['group']+'.json')
        if case_path.exists():
            case=load(case_path);completed+=1;total_candidates+=len(case['candidates']);continue
        row=group['representative']
        observations=load_public_observations(ROOT/'dataset'/row['scene_path'])
        scene=build_scene(observations,baseconfig)
        parts,annotations=read_labels(ROOT,row)
        cup,truth,error=match_target(scene,parts)
        if cup is None:raise RuntimeError('TRAIN target geometry missing: '+row['sample_id'])
        inputs,boxes,views=[],[],[]
        for view in ('sw','se','ne','nw'):
            box=handle_bbox(scene,cup,view,baseconfig['handle']['region_margin_m'])
            if box:
                tensor,_=handle_input(observations[view],scene,cup,view,box,baseconfig['handle']['crop_size'])
                inputs.append(tensor);boxes.append(box);views.append(view)
        with torch.inference_mode():
            probabilities=model.handle(torch.stack(inputs).to(model.device)).softmax(1)
            candidates=generate_handle_candidates(probabilities,views,boxes,observations,scene,cup,baseconfig['handle'],model.prior,proposal)
            old,_=legacy_choose_handle(probabilities,views,boxes,observations,scene,cup,baseconfig['handle'],model.prior)
        if not candidates:raise RuntimeError('No TRAIN candidates: '+row['sample_id'])
        legacy=next(c for c in candidates if c['is_legacy'])
        assert old['pixel_uv']==legacy['prediction']['pixel_uv'] and old['selected_view']==legacy['prediction']['selected_view']
        np.testing.assert_allclose(old['world_xyz_m'],legacy['prediction']['world_xyz_m'],atol=1e-12)
        if completed<2:
            for c in candidates:
                expected=command_from_prediction(observations,c['prediction'])['command']
                for field in ['position_world','quaternion_xyzw']:
                    np.testing.assert_allclose(c['command'][field],expected[field],atol=1e-12)
        save(case_path,{'group':group['group'],'row':row,'members':group['members'],'candidates':candidates,
            'target_association_for_training_only':True,'matching_error_m':error,
            'no_gt_in_features':True,'candidate_and_pose_source':'public RGB-D only'})
        completed+=1;total_candidates+=len(candidates)
        if completed%10==0 or completed==len(selected):log('prepare',groups=completed,total_groups=len(selected),candidates=total_candidates)
    save(run/'preparation_summary.json',{'fixed_train_requests':1050,'physics_groups':len(groups),'prepared_groups':len(selected),
        'candidates':total_candidates,'legacy_selection_equivalence':'passed','shared_pose_equivalence_first_two_groups':'passed',
        'sampling_policy':'one representative per exact TRAIN collision-scene/target signature; simulator metadata never enters predictor or features'})


def rollouts(run,limit=None,workers=8):
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
    import multiprocessing as mp
    from rollout_worker import rollout_case
    target=min(limit,len(load(run/'train_groups.json'))) if limit else len(load(run/'train_groups.json'))
    start=time.perf_counter();done=0;outcomes=[];submitted=set();futures={}
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        while done<target:
            available=sorted((run/'cases').glob('*.json'))
            if limit:available=available[:limit]
            for p in available:
                if p.name not in submitted and len(futures)<workers*3 and len(submitted)<target:
                    futures[pool.submit(rollout_case,str(p),str(run/'rollouts'/p.name))]=p
                    submitted.add(p.name)
            if not futures:
                time.sleep(2);continue
            ready,_=wait(futures,timeout=15,return_when=FIRST_COMPLETED)
            for f in ready:
                path=futures.pop(f);result=f.result();outcomes.append(result);done+=1
                case=load(path);legacy=next(i for i,c in enumerate(case['candidates']) if c['is_legacy'])
                log('robot_labels',done=done,total=target,sample_id=result['sample_id'],candidates=len(result['results']),
                    successes=sum(r['success'] for r in result['results']),legacy_success=result['results'][legacy]['success'],
                    elapsed_seconds=round(time.perf_counter()-start,1))
    legacy_success=oracle_success=count=0
    for result in outcomes:
        case=load(run/'cases'/(result['group']+'.json'));legacy=next(i for i,c in enumerate(case['candidates']) if c['is_legacy'])
        legacy_success+=result['results'][legacy]['success'];oracle_success+=any(r['success'] for r in result['results']);count+=len(result['results'])
    summary={'train_groups':target,'robot_episodes':count,'legacy_success_groups':legacy_success,'any_success_groups':oracle_success,
        'groups_with_new_success_candidate':oracle_success-legacy_success,'elapsed_seconds':time.perf_counter()-start,'not_a_val_performance_score':True}
    save(run/'rollout_summary.json',summary);log('rollout_complete',**summary)


def export_estimator(model):
    import numpy as np,torch
    if hasattr(model,'estimators_'):
        trees=[];depth=0
        for est in model.estimators_:
            t=est.tree_;values=t.value[:,0,:];probs=values[:,1]/np.maximum(values.sum(1),1e-12)
            trees.append({'feature':torch.tensor(t.feature,dtype=torch.int32),'threshold':torch.tensor(t.threshold,dtype=torch.float64),
                'left':torch.tensor(t.children_left,dtype=torch.int32),'right':torch.tensor(t.children_right,dtype=torch.int32),
                'probability':torch.tensor(probs,dtype=torch.float64)})
            depth=max(depth,t.max_depth)
        return {'kind':'extra_trees','max_depth':depth,'trees':trees}
    trees=[];depth=0
    for predictors in model._predictors:
        n=predictors[0].nodes;depth=max(depth,int(n['depth'].max()))
        trees.append({'feature':torch.tensor(n['feature_idx'].astype('int64')),'threshold':torch.tensor(n['num_threshold'].astype('float64')),
            'left':torch.tensor(n['left'].astype('int64')),'right':torch.tensor(n['right'].astype('int64')),
            'leaf':torch.tensor(n['is_leaf'].astype('bool')),'value':torch.tensor(n['value'].astype('float64'))})
    return {'kind':'hist_gradient_boosting','max_depth':depth,'bias':float(model._baseline_prediction[0,0]),'trees':trees}


def fit(run):
    os.environ['OMP_NUM_THREADS']='4'
    sys.path.insert(0,str(EXP/'training_deps'))
    import numpy as np,torch
    from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
    from inference import critic_probabilities,rank_candidates
    groups=[];x=[];y=[];indices=[]
    for p in sorted((run/'cases').glob('*.json')):
        case=load(p);path=run/'rollouts'/p.name
        if not path.exists():raise RuntimeError('Missing TRAIN rollout '+p.name)
        labels=load(path);begin=len(x)
        x.extend(c['features'] for c in case['candidates']);y.extend(int(r['success']) for r in labels['results'])
        groups.append({'case':case,'begin':begin,'end':len(x),'holdout':int(case['group'][:8],16)%5==0})
    x=np.asarray(x,np.float32);y=np.asarray(y,np.int64)
    held=np.zeros(len(y),bool)
    for g in groups:
        if g['holdout']:held[g['begin']:g['end']]=True
    configs=[('extra_trees_leaf2',lambda:ExtraTreesClassifier(n_estimators=128,max_depth=18,min_samples_leaf=2,max_features=.9,n_jobs=4,random_state=29)),
        ('extra_trees_leaf5',lambda:ExtraTreesClassifier(n_estimators=128,max_depth=14,min_samples_leaf=5,max_features=.9,n_jobs=4,random_state=29)),
        ('hist_gbdt',lambda:HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=15,max_depth=8,min_samples_leaf=15,l2_regularization=1.,learning_rate=.06,random_state=29))]
    metrics=[];best=None
    for name,build in configs:
        model=build();model.fit(x[~held],y[~held]);p=model.predict_proba(x)[:,1].astype(np.float32)
        # Select policy on held-out TRAIN groups, never on VAL results.
        best_local=None
        for margin in [.0,.05,.10,.15,.25]:
            for minimum in [.0,.65,.80,.90]:
                for safe in [.90,.97,1.01]:
                    correct=legacy_correct=changed=regressions=gains=0
                    for g in groups:
                        if not g['holdout']:continue
                        cs=g['case']['candidates'];q=p[g['begin']:g['end']];labels=y[g['begin']:g['end']]
                        legacy=next(i for i,c in enumerate(cs) if c['is_legacy']);pick=int(np.argmax(q+np.array([c['legacy_score'] for c in cs])*1e-5))
                        if q[legacy]>=safe or q[pick]<minimum or q[pick]-q[legacy]<margin:pick=legacy
                        correct+=int(labels[pick]);legacy_correct+=int(labels[legacy]);changed+=pick!=legacy
                        regressions+=int(labels[legacy]==1 and labels[pick]==0);gains+=int(labels[legacy]==0 and labels[pick]==1)
                    rule={'enabled':True,'margin':margin,'min_probability':minimum,'legacy_safe_probability':safe}
                    score=(correct,-regressions,-changed,margin,minimum,-safe)
                    item={'model':name,'rule':rule,'holdout_successes':correct,'holdout_legacy_successes':legacy_correct,
                        'holdout_groups':sum(g['holdout'] for g in groups),'gains':gains,'regressions':regressions,'changes':changed,'selection_tuple':score}
                    if best_local is None or score>best_local['selection_tuple']:best_local=item
        metrics.append(best_local);log('critic_calibration',**best_local)
        if best is None or best_local['selection_tuple']>best[0]['selection_tuple']:best=(best_local,build)
    selected,build=best
    model=build();model.fit(x,y)
    pack=export_estimator(model);pack['selection_rule']=selected['rule'];pack['feature_count']=x.shape[1]
    pack['training_samples']=len(y);pack['train_only']=True;pack['calibration']=selected
    conf=load(run/'config.json');pack['proposal_config']={'per_view_candidates':conf['per_view_candidates'],'min_separation_m':conf['min_candidate_separation_m']}
    actual=critic_probabilities(x[:512],pack);expected=model.predict_proba(x[:512])[:,1]
    np.testing.assert_allclose(actual,expected,atol=1e-6)
    checkpoint=torch.load(ROOT/load(EXP/'config.json')['base_checkpoint'],map_location='cpu',weights_only=True)
    checkpoint['grasp_critic']=pack;checkpoint['selector_version']='cupgraph_graspcritic_v2'
    out=run/'cupgraph_graspcritic_v2.pth';torch.save(checkpoint,out)
    save(run/'critic_training_summary.json',{'fixed_train_requests':1050,'physical_groups':len(groups),'candidate_samples':len(y),
        'positive_labels':int(y.sum()),'negative_labels':int((y==0).sum()),'feature_count':x.shape[1],
        'training_holdout_groups':sum(g['holdout'] for g in groups),'models':metrics,'selected':selected,
        'export_max_abs_error':float(np.max(np.abs(actual-expected))),'checkpoint':str(out),'checkpoint_sha256':sha(out),
        'base_checkpoint_sha256':sha(ROOT/load(EXP/'config.json')['base_checkpoint']),'val_used_for_training':False})
    log('critic_training_complete',checkpoint=str(out),selected=selected)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','rollouts','fit']);parser.add_argument('--run',type=Path);parser.add_argument('--limit',type=int);parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args();run=args.run.resolve() if args.run else create_run();globals()['EVENT_LOG']=run/'events.jsonl';log('start',stage=args.stage,run=str(run))
    if args.stage=='prepare':prepare(run,args.limit)
    elif args.stage=='rollouts':rollouts(run,args.limit,args.workers)
    elif args.stage=='fit':fit(run)
    log('complete',stage=args.stage,run=str(run))
if __name__=='__main__':main()
