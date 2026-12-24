"""Post-protocol continuation experiment. The baseline module is kept frozen."""
import experiment as ex
import numpy as np
import hashlib, csv, io, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiment import N,PROFILES,softmax
Base=ex.Actor
def allow(age,ids,mask,t,rotation,cap):
    """Exposure now and at the next 9 fixed-group dispatches."""
    after=np.broadcast_to(age+1,(len(ids),N)).copy()
    slot,rank=np.nonzero(mask)
    after[slot,ids[slot,rank]]=0
    # A client already reset by the backup schedule cannot incur excess age
    # within nine future rounds. Reset clients have zero cost at their reset.
    lag=(np.argsort(rotation.ravel())//5-t-1)%10+1
    dt=np.arange(1,10)
    residual=np.maximum(after[:,None,:]+dt[None,:,None]-8,0)
    return ((residual*(dt[:,None]<lag)).sum(2)<=8*N*cap+1e-10).all(1)
class SafeActor(Base):
    def choose(self,o,ptx,pcomp,remaining,rot,limit,margin):
        age=o['age'] if self.name!='NoAge' else np.zeros(N)
        a=np.minimum(age/8,2)
        scarcity=1/np.sqrt(1+o['count']) if self.name!='NoAge' else np.zeros(N)
        signal=o['loss']+.3*scarcity+.25*np.clip(o['size'],0,2)
        speed=8/o['delay']
        ranks=np.stack([a+.25*signal,signal+.35*a,speed+.6*a,signal+.55*speed+.5*a])
        # Guarantee distinct ranked prefixes. Family 0 gives the cyclic cohort priority.
        if self.name!='NoAge': ranks[0,rot]+=20
        ranks[:,~o['available']]=-np.inf
        order=np.argsort(-ranks,axis=1,kind='stable')[:,:7]
        family=np.arange(24)//6
        ids=order[family]
        m=PROFILES[:,0]; epochs=PROFILES[:,1]
        mask=np.arange(7)<m[:,None]
        radio=(8e6*P/o['rate'][ids]*mask).sum(1)[:,None]/10
        work=o['cpu'][ids]*epochs[:,None]
        duration=CTRL+margin*(radio+work)
        en=.08+margin*(radio*ptx[ids]+pcomp[ids]*work)
        excess=np.maximum(o['age']+1-8,0)/8
        exposure=excess.mean()-(excess[ids]*mask).sum(1)/N
        total=(en*mask).sum(1)
        longest=(duration*mask).max(1)
        costs=np.stack([(1+m)*P,np.maximum(longest/o['deadline']-1,0),total,
                        exposure,.03*m],axis=1)
        good=(o['available'][ids]|~mask).all(1)
        if self.name!='NoGuard':
            good &= ((en<=remaining[ids])|~mask).all(1)
            good &= (costs<=limit+1e-10).all(1)
            good &= longest<=o['deadline']
        if o['matched']:
            good &= (m==6)&(epochs==1)
        good &= allow(o['age'],ids,mask,o['t'],self.rotation,limit[3])
        self.active=good.any()
        if not self.active:
            return np.array([],int),1
        mean=lambda v: (v[ids]*mask).sum(1)/m
        f=np.column_stack([mean(signal),mean(a),mean(scarcity),mean(speed),
            m/7,epochs/2,total/15,longest/o['deadline'],exposure if self.name!='NoAge' else np.zeros(24)])
        self.f=f[good]
        self.probs=softmax(self.f@self.theta)
        self.index=self.rng.choice(len(self.f),p=self.probs)
        j=np.flatnonzero(good)[self.index]
        return ids[j,:m[j]],int(epochs[j])
def job(spec):
    ds,seed=spec
    world=ex.sample_world(ds,seed)
    SafeActor.rotation=world['rotation']
    rows=[]
    for arm in (['head'] if seed<8000 else ['reserved','head','shock']):
        global P,CTRL
        ex.P=P=240*world['c']*4/1e6 if arm=='head' else 4.351528
        ex.CTRL=CTRL=.34188+8*P/40
        sc='shock' if arm=='shock' else 'nominal'
        for name in (['C-FedLAC'] if seed<8000 else ['C-FedLAC','UniformMenu','MaxAge']):
            for cont in ([0] if name=='MaxAge' else [0,1]):
                ex.Actor=SafeActor if cont else Base
                rec,tr=ex.run(world,sc,name)
                rec.update(arm=arm,continuation=cont,
                    trace_sha256=hashlib.sha256(tr.astype('<f8').tobytes()).hexdigest())
                rows.append(rec)
    return rows
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=5)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        specs=[(ds,seed) for ds in ex.CFG['datasets'] for seed in ex.CFG['seeds']+list(range(8101,8113))]
        for j,group in enumerate(pool.map(job,specs)):
            rows.extend(group)
            if j%6==5: print(j+1,len(rows),flush=True)
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    code=buf.getvalue().encode()
    target=Path('results/continuation.csv')
    if args.verify:
        assert code==target.read_bytes()
        print('verified',len(rows))
    else: target.write_bytes(code)
if __name__=='__main__': main()
