"""Post hoc failure diagnostics for 400-round LTE windows, run from the root."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import argparse, csv, hashlib, io, json, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from extended.radio import traces, CACHE

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'plan.json').read_text())
T,N=P['rounds'],P['clients']
K=6


def read(dataset,seed,loose):
    key=f'{dataset}_{seed}'
    if loose:
        meta=(loose/(key+'.json')).read_bytes()
        data=(loose/(key+'.npz')).read_bytes()
    else:
        first=seed-P['seeds'].index(seed)%3
        with zipfile.ZipFile(HERE/'results'/f'{dataset}_{first}.zip') as z:
            meta=z.read(key+'.json')
            data=z.read(key+'.npz')
    with np.load(io.BytesIO(data),allow_pickle=False) as f:
        bank=traces()
        # Recover the observed series directly from saved offsets.
        series=np.stack([bank[i][2][j:j+T+1] for i,j in f['windows']],axis=1)*1.e5
        assert series.shape==(401,50)
        fields=f['fields'].tolist()
        rows=json.loads(meta)
        assert [r['method']+'/'+r['rule'] for r in rows]==P['arms']
        assert f['trace'].shape==(len(rows),T,len(fields))
        for row,x in zip(rows,f['trace']):
            assert (row['dataset'],row['seed'])==(dataset,seed)
            assert row['trace']==hashlib.sha256(x.tobytes()).hexdigest()
            yield diagnose(row,dict(zip(fields,x.T)),series)


def diagnose(r,z,series):
    gen=np.random.default_rng(r['seed']+30000)
    gen.random(N)
    gen.standard_normal((T,N))
    cpu=gen.uniform(.45,1.6,N)*gen.uniform(.92,1.08,(T,N))
    tx=gen.uniform(.08,.24,N)
    work=gen.uniform(.35,.85,N)
    initial=gen.uniform(90,145,N)
    pred=np.maximum(1.,series[:-1])
    actual=series[1:]
    h=.34188+r['mb']/5
    def selected(key):
        return (z[key].astype(np.int64)[:,None]>>np.arange(N))%2==1
    sent=selected('selected_bits')
    done=selected('success_bits')
    unit=8.e5*r['mb']/pred
    planned=(sent*unit).sum(1,keepdims=True)
    air=np.divide(planned*pred,actual,out=3-h-cpu,where=actual>0)
    debit=sent*(.08+cpu*work+tx*air)
    remaining=np.maximum(0,initial-np.vstack([np.zeros(N),debit.cumsum(0)[:-1]]))
    available=remaining>=.5
    outage=sent&(actual==0)
    late=sent&(actual>0)&(h+cpu+air>3)
    short=sent&(debit>remaining)
    assert np.all(available[sent]) and np.array_equal(sent&~done,outage|late|short)
    assert np.array_equal(done,sent&~(outage|late|short))
    np.testing.assert_allclose(np.minimum(debit,remaining).sum(1),z['energy'],atol=1.e-10)
    idle=~sent.any(1)
    clock=np.arange(1,T+1)[:,None]
    ages=clock-np.maximum.accumulate(clock*sent,axis=0)
    np.testing.assert_allclose(np.maximum(ages-8,0).sum(1)/400,z['exposure'])
    due=np.vstack([np.zeros(N,int),ages[:-1]])+1
    # Even unrestricted choice of the six largest age charges cannot clear the gate.
    blocked=(np.sort(np.maximum(due-8,0),axis=1)[:,:-K].sum(1)>120)
    if r['rule']!='waive' and blocked.any():
        assert idle[blocked.argmax():].all() and blocked[blocked.argmax():].all()
    last=int(np.flatnonzero(~idle)[-1]+1) if (~idle).any() else 0
    flags=[]
    alternative=swap_complete=0
    if last<T:
        # Terminal idle suffix starts in array row last. Test the oldest backup
        # and every one-for-one replacement using the *preceding* rate.
        t=last
        pool=np.flatnonzero(available[t])
        pool=pool[np.argsort(-due[t,pool],kind='stable')]
        assert len(pool)>=K
        cand=[pool[:K].copy()]
        for j in reversed(range(K)):
            for new in pool[K:]:
                x=pool[:K].copy()
                x[j]=new
                cand.append(x)
        ids=np.asarray(cand)
        duration=unit[t,ids].sum(1)[:,None]
        energy=.08+1.15*(cpu[t,ids]*work[ids]+duration*tx[ids])
        charge=np.maximum(due[t]-8,0)
        tests=dict(age=(charge.sum()-charge[ids].sum(1)>120)&(r['rule']!='waive'),
                   deadline=(h+1.15*(cpu[t,ids]+duration)>3).any(1),
                   battery=(energy>remaining[t,ids]).any(1),
                   energy=energy.sum(1)>15)
        flags=[k for k,bad in tests.items() if bad[0]]
        assert flags and z['backup'][t]==1
        legal=np.flatnonzero(~np.logical_or.reduce(list(tests.values())))
        alternative=int(len(legal)>0)
        if alternative:
            # Only now replay the first legal candidate at the actual rates.
            new=ids[legal[0]]
            u=1./pred[t,new]
            share=10*u/u.sum()
            speed=share*actual[t,new]
            upload=np.divide(8.e6*r['mb'],speed,out=np.full(K,np.inf),where=speed>0)
            need=.08+work[new]*cpu[t,new]+tx[new]*upload
            swap_complete=int(((h+cpu[t,new]+upload<=3)&(need<=remaining[t,new])).all())
    shortfall=done.sum()<5*T
    age_fail=z['exposure'].mean()>.30+1.e-10
    missed=outage|late|short
    assert r['joint']==int(not (shortfall or age_fail or missed.any())
                        and all(z[k].mean()<=v+1.e-10 for k,v in
                           [('energy',15),('traffic',37.5),('excess',.04),('credit',.25)]))
    return dict(dataset=r['dataset'],seed=r['seed'],arm=r['method']+'/'+r['rule'],
                joint=r['joint'],age_fail=int(age_fail),low_returns=int(shortfall),
                misses=int(missed.sum()),outage=int(outage.sum()),late_positive=int(late.sum()),
                battery_short=int(short.sum()),unavailable_clients=int((~available).any(0).sum()),
                idle=int(idle.sum()),terminal_idle=T-last,first_block=int(blocked.argmax()+1) if blocked.any() else 0,
                terminal_veto='+'.join(flags) if flags else 'none',alternative=alternative,swap_complete=swap_complete)


def main(args):
    if not __debug__:raise RuntimeError('Enable Python assertions for the audit.')
    if not CACHE.is_file():raise FileNotFoundError('Set CFLAC_RADIO to the local pinned NUWiNS ZIP.')
    rows=[r for d in P['datasets'] for s in P['seeds'] for r in read(d,s,args.loose)]
    assert len(rows)==432
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    path=HERE/'results/diagnose.csv'
    if args.write:path.write_text(out.getvalue())
    else:assert path.read_text()==out.getvalue()
    for name,group in [('all',rows),('failed',[r for r in rows if not r['joint']]),
                       ('failed strict age gate',[r for r in rows if not r['joint'] and not r['arm'].endswith('/waive')]),
                       ('failed Waive',[r for r in rows if not r['joint'] and r['arm'].endswith('/waive')])]:
        print(name,len(group),'trajectories')
        print('terminal veto',dict(Counter(r['terminal_veto'] for r in group)))
        print('counts',{k:sum(r[k] for r in group) for k in ('age_fail','low_returns','misses','outage','late_positive','battery_short','idle','terminal_idle','alternative','swap_complete')})
        print('trajectories with',{k:sum(bool(r[k]) for r in group) for k in ('misses','unavailable_clients','terminal_idle','first_block')})
    suffix=[r for r in rows if not r['joint'] and not r['arm'].endswith('/waive') and r['terminal_idle']]
    print('failed non-Waive fallback vetoes including overlaps',
          {k:sum(k in r['terminal_veto'] for r in suffix) for k in ('deadline','battery','energy','age')})
    lag=[r['first_block']-(T+1-r['terminal_idle']) for r in suffix if r['first_block']]
    print('age block in terminal stretch',len(lag),'of',len(suffix),'lag',min(lag),max(lag))
    print('Wrote' if args.write else 'Verified',path.name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--loose',type=Path,help='Use loose JSON/NPZ pairs from a training rerun')
    p.add_argument('--write',action='store_true')
    main(p.parse_args())
