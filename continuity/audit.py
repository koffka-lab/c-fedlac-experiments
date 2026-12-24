"""Independent service audit, including ages, guards, swaps and every debit.

Replay uses the same source mapping but no CNN training or controller code.
For continuous LTE replay the audit uses explicit client-by-client oldest-first
resets instead of the closed form.  Check hashes separately for CNN weights.
"""
from collections import Counter
from functools import lru_cache
import hashlib
import numpy as np
from extended.radio_audit import bits,check
from extended.radio import traces
from continuity.run import windows,P,H

CLOCK=np.arange(1,H+1)
LIMIT=np.array([37.5,.04,15.,.30,.25])
FIELDS='time requested goodput miss traffic excess energy exposure credit jain val_loss val_acc backup max_delay selected_bits success_bits proposed_bits dual_l1 before alarm swaps'.split()

@lru_cache(maxsize=128)
def read(seed):
    obs,initial,specs=windows(seed)
    bank=traces()
    visits=Counter(i for i,start in specs)
    assert sorted(visits.values())==[1]*26+[2]*6+[3]*4
    for i,n in visits.items():
        assert ('/walking/' if n==1 else '/driving/') in bank[i][0]
        starts=sorted(t for index,t in specs if index==i)
        assert all(y-x>=H+1 for x,y in zip(starts,starts[1:]))
    series=np.array([bank[i][2][j:j+H+1] for i,j in specs]).T*100000
    assert np.array_equal(obs,series[1:]) and np.array_equal(initial,series[0])
    return np.maximum(1.,series[:-1]),series[1:]

@lru_cache(maxsize=16)
def resources(seed):
    rng=np.random.default_rng(seed+30000)
    rng.random(50)
    rng.standard_normal((H,50))
    cpu=rng.uniform(.45,1.6,50)*rng.uniform(.92,1.08,(H,50))
    return cpu,rng.uniform(.08,.24,50),rng.uniform(.35,.85,50),rng.uniform(90,145,50)

def sensitivity(mult,cpu,tx,work,start,air,sent,actual,delay,age,mb):
    # Hold requests and bandwidth fixed. Check the battery at each request.
    # No schedule is counted as viable once an unavailable device is requested.
    spend=(.08+mult*(cpu*work+tx*air))*sent
    remaining=np.maximum(0,start-np.vstack([np.zeros(50),np.cumsum(spend,axis=0)[:-1]]))
    possible=(remaining[sent]>=.5).all()
    returned=sent&(delay<=3)&(spend<=remaining)&(actual>0)
    power=np.minimum(spend,remaining).sum()/H
    cost=np.array([mb*(sent.sum()+sent.any(1).sum())/H,
          np.maximum(delay.max(1)/3-1,0).mean(),power,np.maximum(age-8,0).sum()/(H*400),
          .03*returned.sum()/H])
    eligible=possible and np.array_equal(sent,returned) and returned.sum()>=5*H and np.all(cost<=LIMIT+1e-10)
    return int(eligible and power<=3.75+1e-10),int(not possible),int((spend>remaining).any())


def forward(a,depth):
    # Batched sorted ages. Reset the largest six, including previously served clients.
    b=np.sort(a,axis=1)
    safe=np.ones(len(b),bool)
    for j in range(1,10):
        b=np.column_stack([np.zeros((len(b),6),int),b[:,:-6]+1])
        safe &= (depth<j)|(np.maximum(b-8,0).sum(1)<=120)
    return safe


def audit(r,x):
    assert x.shape==(H,len(FIELDS)) and np.isfinite(x).all()
    assert hashlib.sha256(x.tobytes()).hexdigest()==r['trace']
    z=dict(zip(FIELDS,x.T))
    proposed,before,sent,returned=(bits(z[k]) for k in ('proposed_bits','before','selected_bits','success_bits'))
    assert (proposed.sum(1)<=6).all()
    pred,actual=read(r['seed'])
    cpu,tx,work,start=resources(r['seed'])[:4]
    c={'c10':10,'c100':100,'tiny':200}[r['dataset']]
    mb=4*(9*(48+512+1024)+160+513*96+97*c)/1e6
    check(r['mb'],mb,'payload')
    overhead=.34188+mb/5
    unit=8e5*mb/pred
    air=np.divide((unit*sent).sum(1)[:,None]*pred,actual,out=3-overhead-cpu,where=actual>0)
    demand=(.08+cpu*work+tx*air)*sent
    delay=(overhead+cpu+air)*sent
    rem=np.maximum(0,start-np.vstack([np.zeros(50),np.cumsum(demand,axis=0)[:-1]]))
    got=sent&(delay<=3)&(demand<=rem)&(actual>0)
    assert np.array_equal(returned,got)
    avail=rem>=.5
    end=CLOCK[:,None]-np.maximum.accumulate(CLOCK[:,None]*sent,axis=0)
    unserved=np.vstack([np.zeros(50,int),end[:-1]])+1

    def legal(t,m,waive=False):
        t=np.atleast_1d(t)
        m=np.atleast_2d(m)
        duration=(unit[t]*m).sum(1)[:,None]
        cost=(.08+1.15*(cpu[t]*work+tx*duration))*m
        return ((m.sum(1)==6)&(~m|avail[t]).all(1)&(cost.sum(1)<=15)&(cost<=rem[t]).all(1)
                &(((overhead+1.15*(cpu[t]+duration))*m).max(1)<=3)
                &(waive|((np.maximum(unserved[t]-8,0)*~m).sum(1)<=120)))
    t=CLOCK-1
    backup=~legal(t,proposed)
    order=np.argsort(np.where(avail,-unserved,1),kind='stable',axis=1)
    fallback=np.zeros_like(sent)
    np.put_along_axis(fallback,order[:,:6],True,axis=1)
    fallback &= legal(t,fallback,r['rule']=='waive')[:,None]
    expect=np.where(backup[:,None],fallback,proposed)
    assert np.array_equal(expect,before)
    depth=np.minimum(H-CLOCK,{'ahead':9,'one':1}.get(r['rule'],0))
    alarm=before.any(1)&~forward(unserved*~before,depth)
    check(z['alarm'],alarm.astype(int),'alarm')
    for i in np.flatnonzero(alarm):
        base=np.flatnonzero(before[i]).tolist()
        take=sorted(base,key=lambda j:(unserved[i,j],j))
        give=[j for j in order[i] if avail[i,j] and j not in base]
        candidate=before[i].copy()
        for b,g in zip(take,give):
            if unserved[i,b]>=unserved[i,g]:break
            candidate[b]=False
            candidate[g]=True
            if legal(i,candidate)[0] and forward((unserved[i]*~candidate)[None,:],depth[i])[0]:
                expect[i]=candidate
                break
    assert np.array_equal(expect,sent)
    check(z['swaps'],(sent&~before).sum(1),'exchange count')
    done=got.sum(1)
    m=sent.sum(1)
    costs=np.column_stack([(m+(m>0))*mb,np.maximum(delay.max(1)/3-1,0),
              np.minimum(rem,demand).sum(1),np.maximum(end-8,0).sum(1)/400,done*.03])
    counts=got.cumsum(axis=0)
    fairness=counts.sum(1)**2/np.maximum(1,50*(counts**2).sum(1))
    lost=m-done
    for k,v in dict(time=CLOCK,requested=m,goodput=done,miss=(lost>0).astype(int),
                    max_delay=delay.max(1),jain=fairness,backup=backup.astype(int),
                    **dict(zip(FIELDS[4:9],costs.T))).items():
        check(z[k],v,k)
    means=costs.mean(0)
    five=int((means<=LIMIT+1e-10).all())
    joint=int(five and done.sum()>=5*H and not lost.any())
    for k,v in dict(joint=joint,cap=int(joint and means[2]<=3.75+1e-10),five=five,
                    goodput=done.mean(),jain=fairness[-1],miss=(lost>0).mean(),
                    idle=(m==0).mean(),backup=backup.mean(),**dict(zip(FIELDS[4:9],means))).items():
        check(r[k],v,k)
    assert 0<=r['accuracy']<=1 and np.isfinite(r['testloss']) and r['testloss']>=0
    assert ((z['val_acc']>=0)&(z['val_acc']<=1)).all() and (z['val_loss']>=0).all()
    assert r['strict_age']==int(joint and costs[:,3].max()<=.3+1e-10)
    extra={}
    for tag,scale in [('low',.9),('base',1.),('high',1.1)]:
        v,u,f=sensitivity(scale,cpu,tx,work,start,air,sent,actual,delay,end,mb)
        if scale==1.:assert v==r['cap'] and not u
        extra.update({tag+'_pass':v,tag+'_unavailable':u,tag+'_depleted':f})
    return extra,Counter(runs=1,rounds=H,attempts=int(m.sum()),delivered=int(done.sum()),
                   overdue=int(lost.sum()),alarms=int(alarm.sum()),actions=int((z['swaps']>0).sum()),
                   swaps=int(z['swaps'].sum()),joint=joint,cap=int(r['cap']))


def metrics(x):
    z=dict(zip(FIELDS,x.T))
    good=bits(z['success_bits'])
    wait=CLOCK[:,None]-np.maximum.accumulate(CLOCK[:,None]*good,axis=0)
    return dict(deliveries=int(good.sum()),lost=int(z['requested'].sum()-good.sum()),
        initial_lost=int(z['requested'][0]-z['goodput'][0]),joules=z['energy'].sum(),
        per_return=z['energy'].sum()/good.sum() if good.any() else None,
        wait_max=int(wait.max()),wait95=int(np.quantile(wait,.95,method='higher')),
        alarms=int(z['alarm'].sum()),changed=int((z['swaps']>0).sum()),swaps=int(z['swaps'].sum()),
        breach_on_request=int(((z['exposure']>.30)&(z['requested']>0)).any()),
        age_peak=z['exposure'].max(),age_breach=int((z['exposure']>.30).any()),
        floor_failure=int(good.sum()<5*H),age_failure=int(z['exposure'].mean()>.30+1e-10))
