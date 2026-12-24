"""Paired CPU experiments. Run as python -m horizon.run from the package root."""
from extended import replay as sim, radio_audit as radio_check
from extended.pressure import Pricing
import argparse, csv, hashlib, json, time
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

PLAN=json.loads(Path('horizon/plan.json').read_text())
B=3.75

def validate():
    for p,h in PLAN['sources'].items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p

def channels(seed):
    return np.concatenate([sim.rates(seed+1000000*i) for i in range(sim.H//100)])

def setup(h):
    sim.H=sim.ex.H=radio_check.H=h
    radio_check.TIME=np.arange(1,h+1)
    radio_check.resources.cache_clear()
    radio_check.rates=channels
    Pricing.target=B

class Policy(Pricing):
    def __init__(self,name,seed):
        if name.startswith('Static'):
            super().__init__('Fixed2',seed)
            self.price=float(name[6:])
        else:
            super().__init__(name,seed)

def check(r,tr):
    # The original simulator records a 500-return test. Retain that raw field
    # for the existing physical audit and calculate the scaled test separately.
    radio_check.verify(r,tr)
    base=bool(r['five'] and tr[:,2].sum()>=5*len(tr) and not tr[:,3].any())
    extended=bool(base and r['energy']<=B+1e-10)
    return int(base),int(extended)

def job(args):
    ds,seed,arms,out=args
    dev=seed in PLAN['dev']
    h=100 if dev else PLAN['rounds']
    setup(h)
    sim.ex.Actor=Policy
    sim.ex.LAC=tuple(a for a in arms if a!='Rotation')
    w=sim.ex.sample_world(ds,seed)
    w['radio']=channels(seed)
    w['rgb']=np.load('../data/'+ds+'_rgb.npy',mmap_mode='r')
    if dev:
        w['tx']=sim.as_tensor(w['rgb'][w['val']])
        w['ty']=sim.torch.tensor(w['y'][w['val']])
    else:
        w['tx']=sim.as_tensor(w['rgb'][-10000:].copy())
        w['ty']=sim.torch.tensor(w['yt'])
    rows=[];traces=[]
    for name in arms:
        r,tr=sim.simulate(w,name)
        r['base_pass'],r['cap_pass']=check(r,tr)
        if name=='Feedback':
            log=np.array(Pricing.monitor.log)
            np.testing.assert_allclose(log[:-1,0]+log[:-1,2],log[1:,0],rtol=0,atol=1e-10)
            np.testing.assert_allclose(log[:,1],tr[:,6],rtol=0,atol=1e-10)
        rows.append(r);traces.append(tr)
    key=f'{ds}_{seed}'
    (out/(key+'.json')).write_text(json.dumps(rows,indent=1)+'\n')
    np.savez_compressed(out/(key+'.npz'),trace=traces,names=arms,fields=sim.FIELDS)
    return key

def calibrate(out):
    with open('extended/results/transfer_runs.csv') as f:
        base=list(csv.DictReader(f))
    options={}
    data=[]
    for ds in PLAN['datasets']:
        reports=[r for seed in PLAN['dev'] for r in json.loads((out/f'{ds}_{seed}.json').read_text())]
        for k in PLAN['prices']:
            if k in (0,6):
                name='Fixed6' if k==6 else 'NoDual'
                rows=[r for r in base if r['dataset']==ds and r['method']==name]
            else:
                rows=[r for r in reports if r['method']==f'Static{k}']
            assert sorted(int(r['seed']) for r in rows)==PLAN['dev']
            passes=sum(int(r['joint'] if k in (0,6) else r['cap_pass']) for r in rows)
            jain=np.mean([float(r['jain']) for r in rows])
            data.append(dict(dataset=ds,price=k,passes=passes,jain=float(jain)))
        options[ds]=max([r for r in data if r['dataset']==ds],key=lambda r:(r['passes'],r['jain'],-r['price']))['price']
    return dict(choices=options,grid=data)

def arms(k):
    return ['C-FedLAC','Rotation','Feedback','Fixed6']+([] if k==6 else [f'Static{k}'])

def main():
    validate()
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--out',type=Path,default=Path('../horizon_jobs'))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for phase in ['dev','test']:
            if phase=='test':
                decisions=calibrate(a.out)
                print(decisions,flush=True)
                (a.out/'selection.json').write_text(json.dumps(decisions,indent=2)+'\n')
            specs=[(ds,s,['Static2','Static4','Static8'] if phase=='dev' else arms(decisions['choices'][ds]),a.out)
                    for s in PLAN[phase] for ds in PLAN['datasets']]
            for j,key in enumerate(pool.map(job,specs)):
                print(phase,j+1,key,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()
