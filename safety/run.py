"""Prospective paired test of mean-age relief on unseen simulated worlds."""
from extended import replay as sim, radio_audit as chk
from safety import trial
import json,hashlib,time,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=json.loads(Path('safety/plan.json').read_text())

def validate():
    for f,h in P['sources'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h

def job(spec):
    ds,s,out=spec
    w=sim.ex.sample_world(ds,s)
    w['radio']=sim.rates(s)
    w['rgb']=np.load('../data/'+ds+'_rgb.npy',mmap_mode='r')
    w['tx']=sim.as_tensor(w['rgb'][-10000:].copy())
    w['ty']=sim.torch.tensor(w['yt'])
    rows=[];traces=[]
    for name in P['methods']:
        a,x=sim.simulate(w,name)
        chk.verify(a,x)
        b,y=trial.simulate(w,name)
        diff=np.flatnonzero((x!=y).any(axis=1))
        if not len(diff):assert a==b
        else:
            i=diff[0]
            assert x[i,1]==0 and y[i,1]==6 and y[i,7]>.3 and y[i,12]==1
            assert x[i,16]==y[i,16]
        rows.extend((dict(a,rule='strict'),dict(b,rule='mean')))
        traces.extend([x,y])
    k=f'{ds}_{s}'
    (out/(k+'.json')).write_text(json.dumps(rows,indent=1)+'\n')
    np.savez_compressed(out/(k+'.npz'),trace=traces,fields=sim.FIELDS)
    return k

if __name__=='__main__':
    validate()
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('../safety_jobs'))
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(ds,s,a.out) for s in P['seeds'] for ds in P['datasets']]
        for j,key in enumerate(pool.map(job,jobs)):
            print(j+1,key,round(time.monotonic()-start,1),flush=True)
