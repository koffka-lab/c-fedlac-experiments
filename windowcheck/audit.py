"""Offline 5G trace aggregation check. Run from the project root.

python -B -m windowcheck.audit
python -B -m windowcheck.audit --write     # regenerate numerical outputs
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import argparse,csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PLAN=json.loads((ROOT/'prospective/plan.json').read_text())
CACHE=Path(os.environ.get('CFLAC_RADIO',ROOT.parent/'rtmp/nuwins-255526a8b067347377016e825090c02ff0fa1315.zip'))
T,N=100,50
CLOCK=np.arange(1,T+1)[:,None]
TOP=10.-1.e-4  # MHz with slack for the constructive witness

def archive():
    if not CACHE.is_file():
        raise FileNotFoundError('Provide the local pinned NUWiNS archive via CFLAC_RADIO.')
    files=hashlib.sha256()
    traces=[];labels=[]
    with zipfile.ZipFile(CACHE) as z:
        for n in sorted(z.namelist()):
            key=n.partition('/')[2]
            if not (key.startswith('throughput/') and '/5g/' in key and key.endswith('.list')):
                continue
            src=z.read(n)
            files.update(key.encode()+b'\0'+hashlib.sha256(src).digest())
            for line in src.decode('ascii').splitlines():
                if not line or not line[0].isdigit(): continue
                traces.append(np.fromstring(line,sep=',',dtype='<f8'))
                labels.append(key.split('/')[1])
    assert files.hexdigest()==PLAN['heldout_digest']
    assert len(set(v.tobytes() for v in traces))==len(traces)==118
    assert sum(map(len,traces))==169971
    return traces,np.array(labels)


def resources(seed):
    rng=np.random.default_rng(seed+30000)
    rng.random(N);rng.standard_normal((T,N))
    cpu=rng.uniform(.45,1.6,N)*rng.uniform(.92,1.08,(T,N))
    return cpu,rng.uniform(.08,.24,N),rng.uniform(.35,.85,N),rng.uniform(90.,145.,N)


def packet(ds):
    return 4*(9*(48+512+1024)+160+513*96+97*dict(c10=10,c100=100,tiny=200)[ds])/1e6


def windows(series,groups,seed,mode):
    gen=np.random.default_rng(740000+seed)
    ids=gen.permutation(len(series))[:N]
    buf=[]
    for idx in ids:
        r=series[idx]
        if mode=='raw': length=101
        elif mode=='partial': length=max(101,len(r)*4//5)
        elif mode=='whole': length=len(r)
        else: raise ValueError(mode)
        start=int(gen.integers(len(r)-length+1))
        chunks=np.array_split(r[start:start+length],101)
        buf.append([q.mean() for q in chunks[1:]])
    v=np.array(buf).T
    assert v.shape==(T,N) and np.isfinite(v).all() and v.min()>=0.
    return v,groups[ids]


def lower(v,cpu,p):
    # Full 10 MHz channel throughput v in Mbit/s. All eligible clients reset.
    eligible=(3-.34188-p/5-cpu)*v>=8*p
    ell=CLOCK-np.maximum.accumulate(CLOCK*eligible,axis=0)
    cost=np.maximum(ell-8,0).sum(0)
    threshold=np.maximum(0.,3-.34188-cpu)*v/(8+.2*v)
    age=np.zeros(N,int)
    for t in range(T):
        age+=1
        age[p<=threshold[t]]=0
        assert np.array_equal(ell[t],age)
    return eligible,cost


def witness(v,device,p,eligible,lookahead):
    """Construct six-or-idle masks from realised rates and future eligibility."""
    cpu=device[0]
    room=3-.34188-p/5-cpu
    lo=np.divide(80*p,v*room,out=np.full_like(v,np.inf),where=v>0)
    age=np.zeros(N,int)
    masks=[]
    for t in range(T):
        gap=(~eligible[t+1:t+lookahead+1]).cumprod(axis=0).sum(0)
        order=np.lexsort((np.arange(N),lo[t],-(age+gap)))
        used=0.;chosen=[]
        for i in order:
            if used+lo[t,i]<TOP:
                used+=lo[t,i];chosen.append(i)
                if len(chosen)==6:break
        if len(chosen)<6:chosen=[]
        age+=1;age[chosen]=0
        masks.append(sum(1<<int(i) for i in chosen))
    return masks


def check(v,device,p,masks):
    """Recompute every allocation and charge from the masks, independent of ranking."""
    cpu,tx,work,battery=device
    battery=battery.copy()
    age=np.zeros(N,int)
    all_costs=[];returns=0;peak=0.;max_delay=0.
    h=.34188+.2*p
    for t,code in enumerate(masks):
        ids=np.array([i for i in range(N) if (code>>i)&1],dtype=int)
        assert 0<=code<1<<N and len(ids) in (0,6) and np.all(battery[ids]>=.5)
        age+=1
        if len(ids):
            assert np.all(v[t,ids]>0) and np.all(3-h-cpu[t,ids]>0)
            unit=8*p/(v[t,ids]/10)
            required=unit/(3-h-cpu[t,ids])
            assert required.sum()<TOP
            shares=required+(TOP-required.sum())/len(ids)
            assert (shares>0).all() and shares.sum()<=10
            upload=unit/shares
            delay=h+cpu[t,ids]+upload
            spent=.08+tx[ids]*upload+work[ids]*cpu[t,ids]
            assert (delay<=3).all() and (spent<=battery[ids]).all() and spent.sum()<=15
            battery[ids]-=spent
            max_delay=max(max_delay,float(delay.max()))
            energy=float(spent.sum());returns+=len(ids)
            age[ids]=0
        else:
            energy=0.
        peak=max(peak,energy)
        all_costs.append([(len(ids)+bool(len(ids)))*p,0.,energy,np.maximum(age-8,0).sum()/400,.03*len(ids)])
    assert len(all_costs)==100
    means=np.mean(all_costs,axis=0)
    return dict(joint=int(returns>=500 and (means<=[37.5,.04,15.,.30,.25]).all()),
                returns=returns,misses=0,mean_age=round(float(means[3]),10),
                traffic_MB=round(float(means[0]),10),energy_J=round(float(means[2]),10),
                credit=round(float(means[4]),10),peak_J=round(peak,10),
                minimum_residual_J=round(float(battery.min()),10),
                maximum_delay_s=round(max_delay,12))


def as_csv(rows):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return out.getvalue()


def main(write):
    if not __debug__:
        raise RuntimeError('Verification requires Python assertions. Disable optimisation.')
    series,groups=archive()
    selected=np.concatenate([groups[np.random.default_rng(740000+s).permutation(len(series))[:N]]
                             for s in PLAN['seeds']])
    totals={label:int((selected==label).sum()) for label in ('driving','walking','static')}
    assert totals==dict(driving=221,walking=360,static=219)
    print('Assignments, counting each seed once',totals)
    with (ROOT/'prospective/results/outages.csv').open() as src:
        raw={(int(r['seed']),r['task']):float(r['solo_lower_mean']) for r in csv.DictReader(src)
             if r['mode']=='5g' and r['information']=='current'}
    assert len(raw)==48
    diagnostics=[];plans=[]
    for mode in ('raw','partial','whole'):
        for seed in PLAN['seeds']:
            v,g=windows(series,groups,seed,mode)
            device=resources(seed)
            for ds in PLAN['datasets']:
                p=packet(ds)
                eligible,cost=lower(v,device[0],p)
                val=float(cost.sum())/40000
                if mode=='raw':
                    assert abs(raw.pop((seed,ds))-val)<1e-10
                diagnostics.append(dict(mode=mode,seed=seed,dataset=ds,bound=val,
                      excluded=int(val>.3),positive_clients=int((cost>0).sum()),
                      **{h:int(cost[g==h].sum()) for h in ('driving','walking','static')}))
                if val<=.3:
                    # Sensitivity to lookahead in the constructive search.
                    for h in (0,14):
                        masks=witness(v,device,p,eligible,h)
                        stats=check(v,device,p,masks)
                        assert stats['mean_age']+1.e-10>=val
                        if h==14:assert stats['joint']==1
                        plans.append(dict(mode=mode,seed=seed,dataset=ds,lookahead=h,**stats,
                                          masks=' '.join(map(str,masks))))
    assert not raw and len(diagnostics)==144 and len(plans)==12
    for mode in ('raw','partial','whole'):
        r=[x for x in diagnostics if x['mode']==mode]
        value=[x['bound'] for x in r]
        k=[x['positive_clients'] for x in r]
        total=sum(x[h] for x in r for h in ('driving','walking','static'))
        assert abs(total/40000-sum(value))<1.e-9
        pct={h:round(100*sum(x[h] for x in r)/total,3) for h in ('driving','walking','static')}
        print(mode,min(value),max(value),sum(x['excluded'] for x in r),(min(k),max(k)),pct)
    for h in (0,14):
        g=[x for x in plans if x['lookahead']==h]
        print('future slots',h,'joint passes',sum(x['joint'] for x in g),'of',len(g))
        for k in ('returns','mean_age','energy_J','maximum_delay_s'):
            print(k,min(x[k] for x in g),max(x[k] for x in g))
    for name,rows in [('bounds.csv',diagnostics),('schedules.csv',plans)]:
        s=as_csv(rows)
        if write:(HERE/name).write_text(s)
        else:assert (HERE/name).read_text()==s,name
    print('Generated' if write else 'Verified','5G sensitivity and full service ledgers.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    main(p.parse_args().write)
