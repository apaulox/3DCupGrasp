"""TRAIN-only fixed-controller labels. This file is never part of inference."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import hashlib,json,sys,time
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
def rollout_case(case_path,output_path):
    from robot.executor import execute
    case_path,output_path=Path(case_path),Path(output_path)
    digest=hashlib.sha256(case_path.read_bytes()).hexdigest()
    if output_path.exists():
        old=json.loads(output_path.read_text())
        if old.get('complete') and old['case_sha256']==digest:return old
        raise RuntimeError('Unexpected incomplete/stale rollout: '+str(output_path))
    case=json.loads(case_path.read_text()); row=case['row']
    if row['split']!='train':raise ValueError('Only TRAIN robot labels are permitted')
    started=time.perf_counter();results=[]
    for i,candidate in enumerate(case['candidates']):
        result=execute(row,{'status':'attempted','command':candidate['command']},record=False)
        success=bool(result['metric']['success'])
        other=any(v>=.10 for v in result['other_cup_final_rise_m'].values())
        results.append({'candidate_index':i,'success':success,'outcome':'success' if success else ('other_cup_lifted' if other else 'pick_failed'),
            'max_rise_m':result['metric']['max_rise_m'],'terminal_hold_seconds':result['metric']['terminal_hold_seconds']})
    output={'complete':True,'group':case['group'],'sample_id':row['sample_id'],'case_sha256':digest,
        'results':results,'seconds':time.perf_counter()-started,'labels_split':'train'}
    output_path.parent.mkdir(parents=True,exist_ok=True)
    output_path.write_text(json.dumps(output,indent=2)+'\n')
    return output
