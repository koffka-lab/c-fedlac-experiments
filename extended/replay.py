"""Causal throughput replay and end-to-end CNN. Run as python -m extended.replay."""
import experiment as ex
from baselines import Baseline
from extended.native import Native
from extended.lit import HuStream
from extended.net import make_model
from extended.radio import rates
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
import argparse,hashlib,json,time,math
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
N,H,K,B=50,100,6,32
D=3.
METHODS=['C-FedLAC','PPO-L','FedPPOSource','HuStream','ELCS','Hermes','FedCSGreedy','OortSource',
         'Random','Rotation','MaxAge','UniformMenu','NoDual','FedPPO','Hu','FedCS','Oort']
SEEDS=list(range(9101,9113))
LIMIT=np.array([37.5,.04,15.,.30,.25])
FIELDS='time requested goodput miss traffic excess energy exposure credit jain val_loss val_acc backup max_delay selected_bits success_bits proposed_bits dual_l1'.split()

def as_tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(0,3,1,2).float().div_(64.).sub_(2.)
@torch.no_grad()
def test(m,x,y):
    scores=torch.cat([m(z) for z in x.split(256)])
    return float(F.cross_entropy(scores,y)),float((scores.argmax(1)==y).double().mean())

def mask(ids):
    return sum(1<<int(i) for i in ids)

def simulate(w,name,reserve=0):
    c=w['c']; seed=w['seed']
    torch.manual_seed(seed+90100)
    m=make_model(c).to(memory_format=torch.channels_last)
    params=list(m.parameters())
    vel=[torch.zeros_like(p) for p in params]
    ex.P=pkt=sum(p.element_size()*p.numel() for p in params)/1e6
    ex.CTRL=ctrl=.34188+8*pkt/40
    act=ex.Actor(name,seed) if name in ex.LAC else None
    sel=None
    if name in ex.OTHERS: sel=Baseline(name,N,K,seed)
    if name in ['OortSource','FedPPOSource','FedCSGreedy']: sel=Native(name,N,K,seed)
    if name=='HuStream': sel=HuStream(N,K,seed)
    battery=w['batter'].copy()
    ptx,pcomp=w['ptx'],w['pcomp']
    age=np.zeros(N); count=age.copy(); last=np.ones(N)
    val=w['val'][::5]
    vx,vy=as_tensor(w['rgb'][val]),torch.tensor(w['y'][val])
    prev,acc=test(m,vx,vy)
    rows=[]
    for t in range(H):
        # First block is a cold start with a 4 Mbit/s/MHz prior. Never read forward.
        rate=w['radio'][t-1] if t else np.full(N,4e6)
        cpu=w['cpu'][t]; seconds=8e6*pkt/rate
        rot=w['rotation'][t%10]
        ix=w['ids'][t,:,:B]
        o=dict(matched=True,loss=last.copy(),size=w['size']/w['size'].mean(),
               delay=ctrl+cpu+seconds,energy=.08+seconds*ptx+cpu*pcomp,
               available=battery>=.5,rate=rate,count=count.copy(),age=age.copy(),
               battery=battery/w['batter'],cpu=cpu,deadline=D,budget=LIMIT[2],t=t,
               payload_mb=pkt,mb=pkt,ptx=ptx,pcomp=pcomp,control_s=ctrl,raw_size=w['size'],batch=B)
        if name=='HuStream':
            o['hist']=np.bincount((w['y'][ix]+np.arange(N)[:,None]*c).ravel(),minlength=N*c).reshape(N,c)
        if act:
            ids,epochs=act.choose(o,ptx,pcomp,battery,rot,LIMIT,1.15)
            assert epochs==1
        else:
            if sel: score=sel.score(o)
            elif name=='Random': score=w['random'][t]
            elif name=='FedCS': score=-o['delay']
            elif name=='Oort':
                score=np.sqrt(o['size'])*last*np.minimum(1,D/o['delay'])**2+.2*np.sqrt(np.log(t+2)/(1+count))
            elif name=='Rotation': score=np.isin(np.arange(N),rot)*1.+w['random'][t]*.01
            elif name=='MaxAge': score=age+w['random'][t]*.01
            else: raise ValueError(name)
            order=np.argsort(-score,kind='stable')
            ids=order[(o['available'] & np.isfinite(score))[order]][:K]
        if reserve:
            # Sensitivity only. Reserve the oldest slots, keep the selector order
            # among the residual proposals and fill vacancies by decreasing age.
            pool=np.flatnonzero(o['available'])
            oldest=pool[np.lexsort((pool,-age[pool]))]
            ids=np.asarray(list(dict.fromkeys([*oldest[:reserve],*ids,*oldest]))[:K],dtype=int)
        initial=mask(ids)
        def legal(s):
            if len(s)!=K or not o['available'][s].all(): return False
            a=age+1; a[s]=0
            dur,energy=ex.allocation(s,1,o,ptx,pcomp)
            return bool((.08+1.15*energy<=battery[s]).all() and (.08+1.15*energy).sum()<=LIMIT[2]
                        and ctrl+1.15*dur.max()<=D and np.maximum(a-8,0).mean()/8<=LIMIT[3]+1e-10)
        backup=not legal(ids)
        if backup:
            pool=np.flatnonzero(o['available'])
            ids=pool[np.lexsort((pool,-age[pool]))][:K]
            if not legal(ids): ids=ids[:0]
        assert len(ids)==len(np.unique(ids))
        selected=np.zeros(N,bool);selected[ids]=True
        actual=selected.copy(); delay=np.zeros(N); spent=np.zeros(N)
        if len(ids):
            # Equal predicted upload time, then realized rate from the next block.
            shares=10*seconds[ids]/seconds[ids].sum()
            air=8e6*pkt/(shares*w['radio'][t,ids])
            delay[ids]=ctrl+cpu[ids]+air
            demand=.08+ptx[ids]*air+pcomp[ids]*cpu[ids]
            spent[ids]=np.minimum(battery[ids],demand)
            actual[ids]=(delay[ids]<=D)&(demand<=battery[ids])
            battery-=spent
        good=np.flatnonzero(actual)
        miss=bool((selected&~actual).any())
        rms=np.zeros(N); nats=rms.copy(); la=rms.copy()
        vl=prev
        if len(good):
            indices=ix[good].reshape(-1)
            x=as_tensor(w['rgb'][indices])
            y=torch.tensor(w['y'][indices])
            m.zero_grad(set_to_none=True)
            z=m(x)
            losses=F.cross_entropy(z,y,reduction='none')
            losses.mean().backward()
            # Single local step, equal batches, shared starting state. Momentum at server.
            lr=.035*(.55+.45*math.cos(math.pi*t/(H-1)))
            with torch.no_grad():
                for p,v in zip(params,vel):
                    v.mul_(.9).add_(p.grad)
                    p.add_(v,alpha=-lr)
                ce=losses.reshape(-1,B)
                nats[good]=ce.mean(1).numpy()
                rms[good]=ce.square().mean(1).sqrt().numpy()
                la[good]=(z.argmax(1)==y).reshape(-1,B).float().mean(1).numpy()
            last[good]=nats[good]/np.log(c)
            vl,acc=test(m,vx,vy)
        count+=actual; age+=1; age[ids]=0
        costs=np.array([(len(ids)+int(len(ids)>0))*pkt,max(0,delay.max()/D-1),
                        spent.sum(),np.maximum(age-8,0).mean()/8,.03*len(good)])
        reward=np.clip(15*(prev-vl),-1,1)+.08*len(good)-.5*miss-.02*costs[2]
        prev=vl
        if act: act.step(reward,costs/LIMIT)
        if sel:
            o.update(spent=spent,actual_delay=delay,global_acc=acc,local_acc=la,
                     post_loss=last.copy(),rms_loss=rms,loss_nats=nats)
            sel.feedback(selected,actual,reward,o)
        jain=count.sum()**2/max(1,N*(count@count))
        rows.append([t+1,len(ids),len(good),int(miss),*costs,jain,vl,acc,int(backup),
                     delay.max(),mask(ids),mask(good),initial,act.dual.sum() if act else 0.])
    tr=np.array(rows)
    assert np.isfinite(tr).all()
    loss,acc=test(m,w['tx'],w['ty'])
    assert np.isfinite(loss)
    fp=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in params)).hexdigest()
    mean=tr.mean(0)
    cost=mean[4:9]; ok=bool((cost<=LIMIT+1e-10).all())
    happy=ok and tr[:,2].sum()>=500 and mean[3]==0
    row=dict(dataset=w['dataset'],seed=seed,method=name,mb=pkt,accuracy=acc,testloss=loss,
             joint=int(happy),five=int(ok),jain=jain,goodput=mean[2],miss=mean[3],
             backup=mean[12],idle=(tr[:,1]==0).mean(),**dict(zip(FIELDS[4:9],cost)),
             restart=sel.sel.restarts if name=='OortSource' else 0,model=fp,
             trace=hashlib.sha256(tr.tobytes()).hexdigest())
    return row,tr

def task(spec):
    ds,seed,methods,out,*extra=spec
    w=ex.sample_world(ds,seed)
    w['radio']=rates(seed)
    w['rgb']=np.load('../data/'+ds+'_rgb.npy',mmap_mode='r')
    w['tx']=as_tensor(w['rgb'][-10000:].copy())
    w['ty']=torch.tensor(w['yt'])
    key=ds+'_'+str(seed)
    rows=[]; ts=[]
    for method in methods:
        r,tr=simulate(w,method,*extra)
        rows.append(r); ts.append(tr)
    (out/(key+'.json')).write_text(json.dumps(rows,indent=1))
    np.savez_compressed(out/(key+'.npz'),trace=np.stack(ts),names=methods,fields=FIELDS)
    return key
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('../cnn_jobs'))
    p.add_argument('--workers',type=int,default=6)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[(ds,seed,METHODS,args.out) for seed in SEEDS for ds in ex.CFG['datasets']]
    if args.pilot: jobs=[('c10',9000,METHODS,args.out)]
    t=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j,k in enumerate(pool.map(task,jobs)):
            print(j+1,len(jobs),k,round(time.monotonic()-t,2),flush=True)
