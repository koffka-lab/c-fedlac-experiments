"""Execute from the package root with python -m prospective.run."""
from prospective import sim
from prospective.design import windows,P
import time,argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def job(spec):
    ds,seed,mode,out=spec
    w=sim.ex.sample_world(ds,seed)
    w['radio'],w['prior']=windows(mode,seed)
    w['rgb']=np.load('../data/'+ds+'_rgb.npy',mmap_mode='r')
    w['tx']=sim.as_tensor(w['rgb'][-10000:].copy())
    w['ty']=sim.torch.tensor(w['yt'])
    rows=[]; traces=[]
    for arm in P['modes'][mode]:
        name,rule=arm.split('/')
        r,x=sim.simulate(w,name,rule)
        r.update(mode=mode,cap=int(r['joint'] and r['energy']<=P['budget']+1e-10))
        rows.append(r)
        traces.append(x)
    if mode=='warm':
        i,j=(P['modes'][mode].index(s+'/strict') for s in ('Static4','Init4'))
        assert rows[i]['model']==rows[j]['model'] and np.array_equal(traces[i],traces[j])
    key=f'{mode}_{ds}_{seed}'
    np.savez_compressed(out/(key+'.npz'),trace=traces,fields=sim.FIELDS)
    (out/(key+'.json')).write_text(json.dumps(rows,sort_keys=True,indent=1)+'\n')
    return key

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('../prospective_jobs'))
    p.add_argument('--repeat',action='store_true',help='Repeat first seed in each stratum')
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    seeds=P['seeds'][:1] if args.repeat else P['seeds']
    jobs=[(d,s,m,args.out) for m in P['modes'] for s in seeds for d in P['datasets']]
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,key in enumerate(pool.map(job,jobs)):
            print(i+1,len(jobs),key,round(time.monotonic()-t,1),flush=True)
