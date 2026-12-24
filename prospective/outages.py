"""Post hoc service diagnostics, with no model training or primary hypothesis tests.

Construct schedules with six oldest eligible clients, screening the growing
set against the 15% margin. Use either the causal or the realised rate.
Verify the resulting masks independently by vectorised service accounting.
"""
import numpy as np
import csv,io,argparse
from pathlib import Path
from prospective.check import read, resources, bits, P, CLOCK, LIMIT

def choose(cpu,tx,work,capacity,seen,payload):
    fixed=.34188+payload/5
    age=np.zeros(50,int)
    budget=capacity.copy()
    codes=[]
    for i in range(100):
        # Resource headroom at the observed rate. No request-age veto.
        indices=np.lexsort((np.arange(50),-age))
        ids=[]
        for j in indices:
            if budget[j]<.5 or seen[i,j]<=1:continue
            cand=np.array(ids+[j])
            air=(8e5*payload/seen[i,cand]).sum()
            delay=fixed+1.15*(cpu[i,cand]+air)
            amount=.08+1.15*(work[cand]*cpu[i,cand]+tx[cand]*air)
            if max(delay)<=3 and amount.sum()<=15 and np.all(amount<=budget[cand]):
                ids.append(j)
                if len(ids)==6:break
        if len(ids)<6:ids=[]
        codes.append(sum(1<<int(j) for j in ids))
        age+=1
        if ids:
            age[ids]=0
            # Actual service costs are known only after the dispatch.
            predicted=seen[i,ids]
            duration=(8e5*payload/predicted).sum()
            gross=yield (i,ids,predicted,duration)
            budget[ids]-=np.minimum(budget[ids],.08+work[ids]*cpu[i,ids]+tx[ids]*gross)
    yield codes


def run(mode,ds,s,oracle):
    prior,real=read(mode,s)
    cpu,tx,work,capacity=resources(s)[:4]
    payload=4*(9*(48+512+1024)+160+513*96+97*dict(c10=10,c100=100,tiny=200)[ds])/1e6
    fixed=.34188+payload/5
    seen=real if oracle else prior
    scheduler=choose(cpu,tx,work,capacity,seen,payload)
    task=next(scheduler)
    while isinstance(task,tuple):
        i,q,rate,air=task
        task=scheduler.send(np.divide(air*rate,real[i,q],out=3-fixed-cpu[i,q],where=real[i,q]>0))
    codes=np.array(task,dtype='int64')
    m=bits(codes)
    assert set(m.sum(1))<={0,6}
    # Independent audit via explicit bandwidth shares.
    weighted=m/np.maximum(1,seen)
    share=10*weighted/np.maximum(1.e-30,weighted.sum(1,keepdims=True))
    np.testing.assert_allclose(share.sum(1),10*m.any(1))
    air=np.divide(8e6*payload,share*real,out=3-fixed-cpu,where=m&(real>0))
    duration=(fixed+cpu+air)*m
    demand=(.08+cpu*work+tx*air)*m
    remain=np.maximum(0,capacity-np.vstack([np.zeros(50),demand.cumsum(0)[:-1]]))
    done=m&(duration<=3)&(demand<=remain)&(real>0)
    plan=np.divide(8e6*payload,share*seen,out=np.zeros_like(real),where=m)
    reserved=(.08+1.15*(cpu*work+tx*plan))*m
    assert (remain[m]>=.5).all() and (reserved<=remain+1e-10).all()
    assert reserved.sum(1).max()<=15+1e-10 and np.max(((fixed+1.15*(cpu+plan))*m))<=3+1e-10
    def charges(mask):
        a=CLOCK[:,None]-np.maximum.accumulate(CLOCK[:,None]*mask,axis=0)
        return np.maximum(0,a-8).sum(1)/400
    lower=charges(real>0)
    # Necessary condition for any zero-miss attempt, giving each client
    # the entire channel in every round, ignoring batteries and contention.
    room=3-.34188-cpu
    ceiling=room*real/(.2*real+8e5)
    solo=charges(ceiling>=payload)
    # Independent loop over the service equation, including broadcast time.
    clock=np.zeros(50,dtype=int)
    for t in range(100):
        clock+=1
        clock[(3-fixed-cpu[t])*real[t]>=8e5*payload]=0
        assert np.maximum(clock-8,0).sum()/400==solo[t]
    # Largest positive breakpoint satisfying the lower-bound requirement.
    points=np.unique(ceiling[ceiling>0])
    left,right=-1,len(points)
    while left+1<right:
        middle=(left+right)//2
        if charges(ceiling>=points[middle]).sum()<=30+1e-10:left=middle
        else:right=middle
    max_payload=0 if left<0 else points[left]
    if left>=0:assert charges(ceiling>=max_payload).sum()<=30+1e-10
    if right<len(points):assert charges(ceiling>=points[right]).sum()>30+1e-10
    realised=charges(m)
    errors=int((m&~done).sum())
    if not errors: assert np.all(realised+1e-10>=solo)
    if not errors: assert np.all(realised+1e-10>=lower)
    cost=np.column_stack([(m.sum(1)+m.any(1))*payload,np.maximum(0,duration.max(1)/3-1),
        np.minimum(demand,remain).sum(1),realised,.03*done.sum(1)])
    five=(cost.mean(0)<=LIMIT+1e-10).all()
    return dict(mode=mode,task=ds,seed=s,information='current' if oracle else 'previous',
         joint=int(five and not errors and done.sum()>=500),deliveries=done.sum(),missed=errors,
         outage_misses=int((m&(real==0)).sum()),mean_age=realised.mean(),peak_age=realised.max(),
         solo_lower_mean=solo.mean(),solo_lower_peak=solo.max(),max_payload=max_payload,
         outage_lower_mean=lower.mean(),outage_lower_peak=lower.max(),energy=cost[:,2].mean(),
         max_delay=duration.max(),masks=' '.join(map(str,codes)))

def main(write):
    rows=[run(m,d,s,c) for m in ['sample','5g'] for c in [False,True] for d in P['datasets'] for s in P['seeds']]
    for m in ['sample','5g']:
        for c in ['previous','current']:
            g=[r for r in rows if r['mode']==m and r['information']==c]
            print('solo age bound',min(r['solo_lower_mean'] for r in g),max(r['solo_lower_mean'] for r in g),'payload ceiling',min(r['max_payload'] for r in g),max(r['max_payload'] for r in g))
            print(m,c,'passes',sum(r['joint'] for r in g),'strict',sum(r['joint'] and r['peak_age']<=.3 for r in g),
                  'maximum floor',max(r['outage_lower_mean'] for r in g),
                  'missed',sum(r['missed'] for r in g),'outage misses',sum(r['outage_misses'] for r in g),
                  'returns',min(r['deliveries'] for r in g),max(r['deliveries'] for r in g),
                  'ages',max(r['mean_age'] for r in g))
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    path=Path('prospective/results/outages.csv')
    if write:path.write_text(out.getvalue())
    else:assert path.read_text()==out.getvalue()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    main(p.parse_args().write)
