"""CPU-only C-FedLAC experiment. Run from this directory. No access to archival weights."""
import os
for var in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse, csv, hashlib, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np

CFG=json.loads(Path('protocol.json').read_text())
N,K,H=50,10,CFG['rounds']
P=4.351528                # decimal MB per reserved model packet
CTRL=.34188+8*P/40
BATCH=64
FLOOR=5
LAC=('UniformMenu','C-FedLAC','PPO-L','NoGuard','NoAge','NoDual')
OTHERS=('FedPPO','Hu','ELCS','Hermes')
PROFILES=np.array([[m,e] for r in range(4) for m in range(5,8) for e in (1,2)])
def softmax(x):
    a=np.exp(x-x.max(axis=-1,keepdims=True))
    return a/a.sum(axis=-1,keepdims=True)

@lru_cache(maxsize=1)
def load(dataset):
    with np.load('../data/'+dataset+'.npz',allow_pickle=False) as d:
        return [d[k] for k in ('X','y','T','z')]

def sample_world(dataset,seed):
    x,y,xt,yt=load(dataset)
    rng=np.random.default_rng(seed)
    c=int(y.max())+1
    # The controller never sees held-out examples. Reserve 1000 balanced control records.
    val=[]; parts=[[] for _ in range(N)]
    for label in range(c):
        ix=rng.permutation(np.flatnonzero(y==label))
        val.extend(ix[:1000//c])
        ix=ix[1000//c:]
        counts=rng.multinomial(len(ix),rng.dirichlet(np.full(N,.5)))
        for part,chunk in zip(parts,np.split(ix,counts.cumsum()[:-1])):
            part.extend(chunk)
    size=np.array(list(map(len,parts)))
    assert size.min()>0 and size.sum()+len(val)==len(y)
    assert np.unique([i for p in parts for i in p]+val).size==len(y)
    # Center on the control split. Use a common scalar; data remain float32.
    mu=x[val].mean(0)
    x=(x-mu)*6
    xt=(xt-mu)*6
    ids=np.stack([rng.choice(p,(H,BATCH),replace=True) for p in parts],axis=1)
    rng=np.random.default_rng(seed+30000)
    # Reported spectral efficiency, computation time, power and task energy.
    base=rng.uniform(3.6,7.4,N)
    walk=rng.standard_normal((H,N))
    for t in range(1,H):
        walk[t]=.85*walk[t-1]+np.sqrt(1-.85**2)*walk[t]
    rate=np.clip(base*np.exp(.16*walk),2.4,8.5)*1e6
    cpu=rng.uniform(.45,1.6,N)*rng.uniform(.92,1.08,(H,N))
    ptx=rng.uniform(.08,.24,N)
    pcomp=rng.uniform(.35,.85,N)
    batter=rng.uniform(90,145,N)
    mult=rng.uniform(.87,1.15,(H,N))
    burst=rng.uniform(1.25,2.4,(H,N))
    cohort=rng.choice(N,20,replace=False)
    rotation=rng.permutation(N).reshape(10,5)
    random=rng.random((H,N))
    return locals()

def evaluate(x,y,w):
    p=softmax(x@w)
    return float(-np.log(p[np.arange(len(y)),y].clip(1e-20)).mean()),float((p.argmax(1)==y).mean())

def learn(x,y,w,e):
    # Simultaneous one/two-pass local SGD on each sampled shard. Equal FedAvg weights.
    m,b=y.shape
    a=np.broadcast_to(w,(m,*w.shape)).copy()
    for it in range(e):
        p=softmax(x@a)
        ix=np.arange(m)[:,None],np.arange(b),y
        if it==0:
            acc=(p.argmax(2)==y).mean(1)
            loss=-np.log(p[ix].clip(1e-20)).mean(1)/np.log(w.shape[1])
        p[ix]-=1
        a-=np.float32(.85/b)*(x.transpose(0,2,1)@p)
    return a.mean(0),loss,acc

def allocation(ids,e,o,ptx,pcomp):
    # Equal upload duration at reported rates. Arrays ... x clients.
    seconds=8e6*P/o['rate'][ids]
    air=seconds.sum(axis=-1,keepdims=True)/10
    cpu=o['cpu'][ids]*e
    duration=air+cpu
    joule=air*ptx[ids]+pcomp[ids]*cpu
    return duration,joule

class Actor:
    def __init__(self,name,seed):
        self.name=name
        self.rng=np.random.default_rng(seed+80000)
        self.theta=np.zeros(9)
        self.dual=np.zeros(5)
        self.critic=0.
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
    def step(self,reward,cost):
        r=reward-self.dual@(cost-.8)
        advantage=r-self.critic
        self.critic+=.12*advantage
        if self.active and self.name!='UniformMenu':
            # PPO-L reuses one old sample for four clipped score steps.
            for _ in range(4 if self.name=='PPO-L' else 1):
                q=softmax(self.f@self.theta)
                ratio=q[self.index]/self.probs[self.index]
                if (advantage>0 and ratio>1.2) or (advantage<0 and ratio<.8): break
                self.theta+=.18*advantage*ratio*(self.f[self.index]-q@self.f)
        if self.name!='NoDual':
            self.dual=np.clip(self.dual+.025*(cost-.8),0,1)

def run(world,scenario,method):
    from baselines import Baseline
    seed=world['seed']
    c=world['c']
    deadline=8 if scenario=='tight' else 12
    limit=np.array([5*P if scenario=='overload' else 37.5,.04,15.,.30,.25])
    cap=min(K,int(limit[0]/P+1e-9)-1,int(limit[4]/.03))
    matched=scenario=='matched'
    if matched: cap=6
    actor=Actor(method,seed) if method in LAC else None
    selector=Baseline(method,N,cap,seed) if method in OTHERS else None
    battery=world['batter'].copy()
    ptx,pcomp=world['ptx'],world['pcomp']
    age=np.zeros(N); count=age.copy(); last=np.ones(N)
    w=np.zeros((world['x'].shape[1],c),np.float32)
    vx,vy=world['x'][world['val']],world['y'][world['val']]
    prev=np.log(c); vacc=1/c
    rows=[]; hist=[]; payments=np.zeros(N)
    for t in range(H):
        factor=world['mult'][t].copy()
        if scenario=='exact': factor.fill(1.)
        if scenario=='shock':
            if t==30: battery[world['cohort']]*=.25
            if 30<=t<70: factor[world['cohort']]=world['burst'][t,world['cohort']]
        rate=world['rate'][t]; cpu=world['cpu'][t]; seconds=8e6*P/rate
        rot=world['rotation'][t%10]
        obs=dict(matched=matched,loss=last.copy(),size=world['size']/world['size'].mean(),
                 delay=CTRL+cpu+seconds,energy=.08+seconds*ptx+cpu*pcomp,
                 available=battery>=.5,rate=rate,count=count.copy(),age=age.copy(),
                 battery=battery/world['batter'],cpu=cpu,deadline=deadline,budget=limit[2],t=t)
        margin=1. if scenario=='exact' else 1.15
        if scenario=='shock' and hist:
            margin=max(margin,float(np.quantile(hist[-100:],.95)))
        if actor:
            idx,e=actor.choose(obs,ptx,pcomp,battery,rot,limit,margin)
        else:
            if selector:
                score=selector.score(obs)
            elif method=='Random':
                score=world['random'][t]
            elif method=='FedCS':
                score=-obs['delay']
            elif method=='Oort':
                score=np.sqrt(obs['size'])*last*np.minimum(1,deadline/obs['delay'])**2
                score+=.2*np.sqrt(np.log(t+2)/(1+count))
            elif method=='MaxAge':
                score=age+world['random'][t]*.01
            elif method=='Rotation':
                score=np.isin(np.arange(N),rot)*1.+world['random'][t]*.01
            else:
                raise ValueError(method)
            order=np.argsort(-score,kind='stable')
            valid=obs['available'] & np.isfinite(score)
            idx=order[valid[order]][:cap]
            if method=='Rotation' and not matched: idx=idx[:5]
            e=1
            # Matched scenario asks all external selectors for 6 at one pass.
            # Preserve priority, fill missing slots by age and repair exposure.
            if matched:
                pool=np.flatnonzero(obs['available'])
                priority=np.zeros(N)
                priority[idx]=np.arange(len(idx),0,-1)
                idx=pool[np.lexsort((-age[pool],-priority[pool]))][:6]
                excess=np.maximum(age+1-8,0)/8
                if (excess.sum()-excess[idx].sum())/N>limit[3]+1e-10:
                    idx=pool[np.lexsort((-priority[pool],-age[pool]))][:6]
                if len(idx)<6 or (excess.sum()-excess[idx].sum())/N>limit[3]+1e-10:
                    idx=idx[:0]
            while idx.size:
                dur,en=allocation(idx,e,obs,ptx,pcomp)
                if (CTRL+margin*dur.max()<=deadline and
                    (.08+margin*en<=battery[idx]).all() and
                    (.08+margin*en).sum()<=limit[2]):
                    break
                idx=idx[:0] if matched else idx[:-1]
        sel=np.zeros(N,bool); sel[idx]=True
        delay=np.zeros(N); spent=np.zeros(N); success=sel.copy()
        if len(idx):
            dur,en=allocation(idx,e,obs,ptx,pcomp)
            delay[idx]=CTRL+factor[idx]*dur
            demand=.08+factor[idx]*en
            spent[idx]=np.minimum(demand,battery[idx])
            success[idx]=(demand<=battery[idx]) & (delay[idx]<=deadline)
            hist.extend(factor[idx].tolist())
            battery-=spent
        miss=bool((sel & ~success).any())
        actual=np.flatnonzero(success)
        a=np.zeros(N)
        if len(actual):
            ii=world['ids'][t,actual]
            w,loss,acc=learn(world['x'][ii],world['y'][ii],w,e)
            last[actual]=loss; a[actual]=acc
            vl,vacc=evaluate(vx,vy,w)
        else:
            vl=prev
        delta=prev-vl; prev=vl
        count+=success
        age+=1; age[sel]=0
        payments+=.03*success
        costs=np.array([(len(idx)+int(len(idx)>0))*P,max(0,delay.max()/deadline-1),
                        spent.sum(),np.maximum(age-8,0).mean()/8,.03*len(actual)])
        fairness=count.sum()**2/max(1.,N*(count@count))
        reward=np.clip(15*delta,-1,1)+.08*len(actual)-.5*miss-.02*costs[2]
        if actor: actor.step(reward,costs/limit)
        if selector:
            obs.update(spent=spent,actual_delay=delay,global_acc=vacc,local_acc=a,post_loss=last.copy())
            selector.feedback(sel,success,reward,obs)
        rows.append([t+1,len(idx),e,len(actual),int(miss),*costs,fairness,vl,vacc,margin,
                     float(np.linalg.norm(actor.theta)) if actor else 0.,
                     float(np.sum(actor.dual)) if actor else 0.,
                     sum(1<<int(i) for i in idx),sum(1<<int(i) for i in actual)])
    data=np.array(rows)
    testloss,acc=evaluate(world['xt'],world['yt'],w)
    mean=data[:,5:10].mean(0)
    five=bool((mean<=limit+1e-10).all())
    floor=count.sum()>=H*FLOOR
    hard=not data[:,4].any()
    assert abs(payments.sum()-mean[-1]*H)<1e-6
    assert np.isfinite(data).all() and np.isfinite(testloss)
    result=dict(dataset=world['dataset'],scenario=scenario,seed=seed,method=method,
                accuracy=acc,testloss=testloss,jain=fairness,miss=data[:,4].mean(),
                goodput=count.mean()*N/H,empty=(data[:,1]==0).mean(),
                **dict(zip(['traffic','excess','energy','exposure','credit'],mean)),
                five=int(five),service=int(floor),hard=int(hard),joint=int(five and floor and hard),
                fingerprint=hashlib.sha256(w.tobytes()).hexdigest())
    return result,data

COLUMNS='round selected epochs goodput miss traffic excess energy exposure credit jain val_loss val_acc margin theta_norm dual_l1 selected_bits success_bits'.split()
def task(arg):
    ds,seed,sc,methods,output=arg
    world=sample_world(ds,seed)
    out=Path(output)
    rows=[]; traces=[]
    for method in methods:
        row,trace=run(world,sc,method)
        rows.append(row); traces.append(trace)
    key=f'{ds}_{sc}_{seed}'
    np.savez_compressed(out/(key+'.npz'),trace=np.stack(traces))
    (out/(key+'.json')).write_text(json.dumps(rows,allow_nan=False))
    return key

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='../work')
    parser.add_argument('--workers',type=int,default=7)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    start=time.monotonic()
    Path(args.out).mkdir(exist_ok=True,parents=True)
    seeds=[6000] if args.pilot else CFG['seeds']
    jobs=[(ds,seed,sc,CFG['methods'],args.out) for ds in CFG['datasets']
          for seed in seeds for sc in CFG['scenarios']]
    if args.replay: jobs=[j for j in jobs if j[1]==7101]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,key in enumerate(pool.map(task,jobs)):
            print(i+1,len(jobs),key,round(time.monotonic()-start,2),flush=True)
