"""LTE replay with one change to the fallback. Compare to extended.replay.simulate.

We retain every physical guard. For an oldest-first fallback rejected only for
age, allow a temporary excursion if the exact minimum remaining age sum,
including the current reset, can still meet the original mean contract.
"""
from extended.replay import (ex, Baseline, Native, HuStream, make_model, as_tensor, mask,
    test, torch, N,H,K,B,D,LIMIT,FIELDS, np, math, hashlib, F)
from ageaudit import lower

def admit(a,spent,t,second):
    charge=np.maximum(a-8,0).mean()/8
    if charge<=LIMIT[3]+1e-10:return True
    if not second:return False
    tail=lower(a.astype(int),6,8)
    assert tail[-1]==0
    return spent+charge+tail[:H-t-1].sum()/400<=H*LIMIT[3]+1e-10

def simulate(w,name,reserve=0):
    accumulated=0.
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
        def legal(s,second=False):
            if len(s)!=K or not o['available'][s].all(): return False
            a=age+1; a[s]=0
            dur,energy=ex.allocation(s,1,o,ptx,pcomp)
            return bool((.08+1.15*energy<=battery[s]).all() and (.08+1.15*energy).sum()<=LIMIT[2]
                        and ctrl+1.15*dur.max()<=D and admit(a,accumulated,t,second))
        backup=not legal(ids)
        if backup:
            pool=np.flatnonzero(o['available'])
            ids=pool[np.lexsort((pool,-age[pool]))][:K]
            if not legal(ids,True): ids=ids[:0]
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
        accumulated+=costs[3]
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
