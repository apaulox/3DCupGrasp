"""Finish the authorized experiment after TRAIN collection, with resumable stage logs."""
from pathlib import Path
import json,os,shutil,subprocess,sys,time
EXP=Path(__file__).resolve().parent;ROOT=EXP.parents[1]
RUN=EXP/'runs/20261129_134037_380306'
def save(d):(RUN/'pipeline_status.json').write_text(json.dumps(d,indent=2)+'\n')
def main():
    start=time.time();save({'stage':'waiting_for_train_rollouts','started':start})
    while True:
        path=RUN/'rollout_summary.json'
        if path.exists() and json.loads(path.read_text()).get('train_groups')==374:break
        time.sleep(10)
    snapshot=RUN/'final_source';snapshot.mkdir(exist_ok=True)
    for p in EXP.iterdir():
        if p.is_file() and p.suffix in ['.py','.json','.md']:shutil.copy2(p,snapshot/p.name)
    stages=[('fit',[sys.executable,str(EXP/'run.py'),'fit','--run',str(RUN)]),
        ('verify',[sys.executable,str(EXP/'evaluate.py'),'verify','--run',str(RUN)]),
        ('evaluate',[sys.executable,str(EXP/'evaluate.py'),'evaluate','--run',str(RUN)]),
        ('export',[sys.executable,str(EXP/'export.py'),'--run',str(RUN)])]
    for name,command in stages:
        save({'stage':name,'started':start,'elapsed_seconds':time.time()-start})
        print('PIPELINE stage:',name,flush=True)
        with (RUN/(name+'_console.log')).open('w') as f:
            process=subprocess.run(command,cwd=ROOT,env={**os.environ,'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},stdout=f,stderr=subprocess.STDOUT)
        if process.returncode:
            save({'stage':name,'failed':True,'returncode':process.returncode,'log':str(RUN/(name+'_console.log'))})
            print((RUN/(name+'_console.log')).read_text()[-5000:],flush=True)
            raise SystemExit(process.returncode)
        print('PIPELINE completed:',name,flush=True)
    save({'stage':'complete','passed':True,'elapsed_seconds':time.time()-start})
    print('PIPELINE complete:',RUN,flush=True)
if __name__=='__main__':main()
