"""CPU evaluation for the uninterrupted mobile trace protocol. Run from root."""
from prospective import sim
from extended.radio import traces
import json,hashlib,time,argparse
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor

P=json.loads(Path('continuity/plan.json').read_text())
H=P['rounds']

def windows(seed):
    bank=traces()
    rng=np.random.default_rng(907000+seed)
    drive=[i for i,(n,_,a) in enumerate(bank) if '/driving/' in n]
    walk=[i for i,(n,_,a) in enumerate(bank) if '/walking/' in n]
    assert len(drive)==10 and len(walk)==26
    triple=set(rng.permutation(drive)[:4])
    specs=[]
    for i in walk+drive:
        n=len(bank[i][2])
        k=1 if i in walk else 2+int(i in triple)
        for j in range(k):
            start=int(rng.integers(n*j//k,n*(j+1)//k-H))
            specs.append([i,start])
    assert len(specs)==50
    rng.shuffle(specs)
    data=np.array([bank[i][2][t:t+H+1] for i,t in specs]).T*1e5
    assert data.shape==(H+1,50)
    return data[1:],data[0],specs

def job(args):
    d,s,dest=args
    sim.H=sim.ex.H=H
    w=sim.ex.sample_world(d,s)
    w['radio'],w['prior'],specs=windows(s)
    w['rgb']=np.load('../data/'+d+'_rgb.npy',mmap_mode='r')
    w['tx']=sim.as_tensor(w['rgb'][-10000:].copy())
    w['ty']=sim.torch.tensor(w['yt'])
    rows=[];tr=[]
    for arm in P['arms']:
        name,rule=arm.split('/')
        r,x=sim.simulate(w,name,rule)
        # The reused simulator's 500-return flag is only for 100-round trials.
        r['joint']=int(r['five'] and not x[:,3].any() and x[:,2].sum()>=H*5)
        r['cap']=int(r['joint'] and r['energy']<=3.75+1e-10)
        r['strict_age']=int(r['joint'] and x[:,7].max()<=.30+1e-10)
        rows.append(r);tr.append(x)
    key=f'{d}_{s}'
    np.savez_compressed(dest/(key+'.npz'),trace=tr,fields=sim.FIELDS,windows=specs)
    (dest/(key+'.json')).write_text(json.dumps(rows,sort_keys=True,indent=1)+'\n')
    return key

if __name__=='__main__':
    for file,h in P['frozen'].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==h,file
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--out',type=Path,default=Path('../mobile_jobs'))
    p.add_argument('--repeat',action='store_true')
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    specs=[(d,s,a.out) for s in (P['seeds'][:1] if a.repeat else P['seeds']) for d in P['datasets']]
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,k in enumerate(pool.map(job,specs)):
            print(i+1,len(specs),k,round(time.monotonic()-t,2),flush=True)
