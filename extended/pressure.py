"""Average-energy intervention. Use unchanged nominal trajectories for the two reference controls."""
import experiment as ex
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import hashlib,argparse,json,time

Original=ex.Actor
TARGETS=[7.5,9.,10.5]
SEEDS=list(range(10101,10113))
ARMS=['Feedback','Fixed2','Fixed6','NoDual','C-FedLAC','ScoreOnly']
# Keep the original menu generator verbatim up to sampling. Intercept the choice
# through the RNG interface so that the random stream advances exactly once.
class PricedDraw:
    def __init__(self,actor,base):
        self.a,self.base=actor,base
    def choice(self,n,p):
        a=self.a
        assert n==len(a.f)
        # Feature 6 stores upper energy over the 15 J instantaneous cap.
        ratio=a.f[:,6]*15/a.b
        a.probs=ex.softmax(a.f@a.theta-a.price*ratio)
        a.drop=float((p-a.probs)@ratio)
        assert a.drop>=-1e-11
        return self.base.choice(n,p=a.probs)

class Pricing(Original):
    def __init__(self,name,seed):
        super().__init__(name,seed)
        self.b=Pricing.target
        self.price={'Fixed2':2.,'Fixed6':6.}.get(name,0.)
        self.log=[]
        if name in ['Feedback','Fixed2','Fixed6']:
            self.rng=PricedDraw(self,self.rng)
        Pricing.monitor=self
    def step(self,reward,cost):
        if self.name in ['C-FedLAC','NoDual']:
            self.log.append([self.dual[2],cost[2]*15,0.,0.])
            return super().step(reward,cost)
        energy=cost[2]*15
        residual=energy/self.b-.95
        utility=reward-(self.price*residual if self.name=='ScoreOnly' else 0.)
        adv=utility-self.critic
        self.critic+=.12*adv
        if self.active:
            self.theta+=.18*adv*(self.f[self.index]-self.probs@self.f)
        new=float(np.clip(self.price+2*residual,0,12)) if self.name in ['Feedback','ScoreOnly'] else self.price
        self.log.append([self.price,energy,new-self.price,self.drop if self.active and hasattr(self,'drop') else 0.])
        self.price=new

def task(spec):
    ds,seed,out=spec
    world=ex.sample_world(ds,seed)
    ex.Actor=Pricing
    ex.LAC=tuple(ARMS)
    rows=[];traces=[];ledgers=[]
    cached={}
    for b in TARGETS:
        Pricing.target=b
        for name in ARMS:
            if name not in cached:
                r,tr=ex.run(world,'nominal',name)
                lg=np.array(Pricing.monitor.log)
                if name in ('NoDual','C-FedLAC'): cached[name]=(r,tr,lg)
            else:
                r,tr,lg=cached[name]
            np.testing.assert_allclose(tr[:,7],lg[:,1],atol=1e-10)
            if name in ('ScoreOnly','Feedback'):
                expected=np.clip(lg[:,0]+2*(lg[:,1]/b-.95),0,12)
                np.testing.assert_allclose(expected,lg[:,0]+lg[:,2])
                np.testing.assert_allclose(expected[:-1],lg[1:,0])
            row=dict(r,allowance=b,nominal=r['joint'],joint=int(r['joint'] and r['energy']<=b+1e-10),
                     excess_j=max(0.,r['energy']-b),price=lg[:,0].mean(),predicted_reduction=lg[:,3].mean()*b,
                     passes=np.mean(tr[:,1]*tr[:,2]),trace=hashlib.sha256(tr.tobytes()+lg.tobytes()).hexdigest())
            rows.append(row); traces.append(tr);ledgers.append(lg)
    key=ds+'_'+str(seed)
    (out/(key+'.json')).write_text(json.dumps(rows,indent=1))
    np.savez_compressed(out/(key+'.npz'),trace=traces,fields=ex.COLUMNS,ledger=ledgers,
                         ledger_fields=['price_before','actual_energy','price_change_extended','predicted_ratio_drop'],
                         names=ARMS,targets=TARGETS)
    return key
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('../price_jobs'))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[(ds,seed,args.out) for ds in ex.CFG['datasets'] for seed in SEEDS]
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j,k in enumerate(pool.map(task,jobs)):
            print(j+1,len(jobs),k,round(time.monotonic()-t,2),flush=True)
