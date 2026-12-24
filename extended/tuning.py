"""Post-hoc sensitivity. Choose constant prices on disjoint seeds using only service metrics."""
from extended.pressure import ex,Pricing,TARGETS,SEEDS
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import argparse,hashlib,json
GRID=np.arange(9)/8.
DEV=list(range(11101,11105))
class Constant(Pricing):
    def __init__(self,name,seed):
        super().__init__('Fixed2',seed)
        self.price=Constant.value
        self.b=1.   # constant multiplies joules directly
def job(arg):
    ds,seed,grid,out=arg
    w=ex.sample_world(ds,seed)
    if seed in DEV:
        # No held-out inputs used even for logging.
        w['xt'],w['yt']=w['x'][w['val']],w['y'][w['val']]
    ex.Actor=Constant
    ex.LAC=('Calibrated',)
    Pricing.target=1.
    rows=[]; arr=[]
    for price in grid:
        Constant.value=float(price)
        r,tr=ex.run(w,'nominal','Calibrated')
        z=dict(r,coefficient=float(price),passes=np.mean(tr[:,1]*tr[:,2]),
               trace=hashlib.sha256(tr.tobytes()).hexdigest())
        if seed in DEV:
            rows.append({k:z[k] for k in ('dataset','seed','coefficient','energy','goodput','joint','trace')})
        else:
            rows.append(z)
        arr.append(tr)
    key=ds+'_'+str(seed)
    (out/(key+'.json')).write_text(json.dumps(rows,indent=1))
    np.savez_compressed(out/(key+'.npz'),trace=arr,prices=grid,fields=ex.COLUMNS)
    return rows
def select(records,b):
    candidates=[]
    for price in GRID:
        rr=[r for r in records if r['coefficient']==price]
        assert len(rr)==len(DEV)
        wins=sum(r['energy']<=b+1.e-10 and r['joint'] for r in rr)
        count=sum(r['goodput'] for r in rr)
        candidates.append((wins,count,-float(price)))
    return -max(candidates)[2]
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--out',type=Path,default=Path('../tuned_jobs'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        params={}
        for ds in ex.CFG['datasets']:
            train=pool.map(job,[(ds,s,GRID,args.out) for s in DEV])
            records=[r for block in train for r in block]
            params[ds]=[select(records,b) for b in TARGETS]
        print('calibration',params,flush=True)
        (args.out/'choices.json').write_text(json.dumps(params,indent=2))
        jobs=[(ds,s,sorted(set(params[ds])),args.out) for ds in params for s in SEEDS]
        print('held out',sum(len(b) for b in pool.map(job,jobs)))
