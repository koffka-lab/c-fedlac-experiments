"""Post hoc service sensitivity on selectors with majority-idle rounds and the focal method."""
from extended.replay import SEEDS,task,ex,ProcessPoolExecutor
from extended.radio_audit import verify
from pathlib import Path
import argparse,time,json,numpy as np

METHODS=['C-FedLAC','ELCS','FedCSGreedy']
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--out',type=Path,default=Path('../repair_jobs'))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    jobs=[(ds,s,METHODS,a.out,4) for ds in ex.CFG['datasets'] for s in SEEDS]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for j,k in enumerate(pool.map(task,jobs)):
            rows=json.loads((a.out/(k+'.json')).read_text())
            with np.load(a.out/(k+'.npz')) as d:
                for r,tr in zip(rows,d['trace']):verify(r,tr)
            print(j+1,len(jobs),k,round(time.monotonic()-start,2),flush=True)
