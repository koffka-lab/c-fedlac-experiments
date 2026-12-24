"""Exploratory service-only replay of Strict and causal fallback exchange."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,csv,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
from extended.native import fedcs_order
from extended.radio import CACHE,traces

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'plan.json').read_text())
T,N,K=400,50,6
METHODS=('FedCSGreedy','MaxAge')
MASK=1<<np.arange(N)
LIMIT=np.array([37.5,.04,15.,.30,.25])


def decide(method,age,battery,rate,cpu,tx,work,ties,p,h,repair):
    """Only current states and preceding observed rates are available here."""
    pool=np.flatnonzero(battery>=.5)
    if method=='FedCSGreedy':
        ids=np.array(fedcs_order(dict(rate=rate,payload_mb=p,available=battery>=.5,
                    cpu=cpu,control_s=h,deadline=3.),K),dtype=int)
    else:
        ids=pool[np.argsort(-(age[pool]+.01*ties[pool]),kind='stable')[:K]]
    proposal=MASK[ids].sum()
    q=np.maximum(age+1-8,0)
    unit=8.e5*p/rate

    def passes(sets):
        x=np.atleast_2d(sets)
        if x.shape[1]!=K:return np.zeros(len(x),bool)
        duration=unit[x].sum(1)[:,None]
        reserve=.08+1.15*(cpu[x]*work[x]+duration*tx[x])
        return ((q.sum()-q[x].sum(1)<=120)&(reserve<=battery[x]).all(1)&
                (reserve.sum(1)<=15)&(h+1.15*(cpu[x]+duration)<=3).all(1))

    if passes(ids)[0]:return ids,proposal,False,False
    order=pool[np.argsort(-age[pool],kind='stable')]
    backup=order[:K]
    if passes(backup)[0]:return backup,proposal,True,False
    if repair and len(order)>K and q.sum()-q[backup].sum()<=120:
        # Youngest selected first, then oldest unselected, matching diagnose.py.
        outsiders=order[K:]
        j=np.repeat(np.arange(K-1,-1,-1),len(outsiders))
        x=np.tile(backup,(len(j),1))
        x[np.arange(len(j)),j]=np.tile(outsiders,K)
        ok=np.flatnonzero(passes(x))
        if len(ok):return x[ok[0]],proposal,True,True
    return backup[:0],proposal,True,False


def replay(method,seed,p,series,repair):
    gen=np.random.default_rng(seed+30000)
    gen.random(N)
    gen.standard_normal((T,N))
    cpu=gen.uniform(.45,1.6,N)*gen.uniform(.92,1.08,(T,N))
    tx=gen.uniform(.08,.24,N)
    work=gen.uniform(.35,.85,N)
    battery=gen.uniform(90,145,N)
    gen.random((T,N));gen.random((T,N))
    gen.choice(N,20,replace=False);gen.permutation(N)
    ties=gen.random((T,N))
    h=.34188+.2*p
    age=np.zeros(N,int)
    trace=[]
    for t in range(T):
        rate=np.maximum(1.,series[t])
        ids,proposal,backup,swap=decide(method,age,battery,rate,cpu[t],tx,work,ties[t],p,h,repair)
        assert len(ids) in (0,K) and (battery[ids]>=.5).all()
        age+=1;age[ids]=0
        cost=0.;peak=0.;returned=ids
        if len(ids):
            seconds=8.e6*p/rate[ids]
            shares=10*seconds/seconds.sum()
            actual=series[t+1,ids]
            air=np.divide(8.e6*p,shares*actual,out=3-h-cpu[t,ids],where=actual>0)
            demand=.08+tx[ids]*air+work[ids]*cpu[t,ids]
            delay=h+cpu[t,ids]+air
            returned=ids[(actual>0)&(delay<=3)&(demand<=battery[ids])]
            spent=np.minimum(demand,battery[ids])
            battery[ids]-=spent
            peak=delay.max()
            cost=spent.sum()
        trace.append([proposal,MASK[ids].sum(),MASK[returned].sum(),backup,len(ids),len(returned),
                     len(returned)<len(ids),peak,(len(ids)+bool(len(ids)))*p,max(0.,peak/3-1),
                     cost,np.maximum(age-8,0).sum()/400,.03*len(returned),swap])
    return np.array(trace)


def pair(r,z,series):
    fields='proposed_bits selected_bits success_bits backup requested goodput miss max_delay traffic excess energy exposure credit'.split()
    p=r['mb']
    original=replay(r['method'],r['seed'],p,series,False)
    for j,k in enumerate(fields):
        if j<7:assert np.array_equal(original[:,j],z[k]),k
        else:np.testing.assert_allclose(original[:,j],z[k],rtol=1.e-11,atol=1.e-11)
    changed=replay(r['method'],r['seed'],p,series,True)
    first=np.flatnonzero(changed[:,-1])
    end=first[0] if len(first) else T
    assert np.array_equal(original[:end],changed[:end])
    if end<T:assert original[end,4]==0 and changed[end,4]==K
    for arm,x in [('strict',original),('repair',changed)]:
        a=dict(zip(fields+['exchange'],x.T))
        means=x[:,8:13].mean(0)
        n=int(a['goodput'].sum())
        lost=int(a['requested'].sum()-n)
        joint=int(not lost and n>=5*T and (means<=LIMIT+1.e-10).all())
        cap=int(joint and means[2]<=3.75+1.e-10)
        strict_age=int(joint and a['exposure'].max()<=.30+1.e-10)
        if arm=='strict':
            assert [joint,cap,strict_age]==[r[k] for k in ('joint','cap','strict_age')]
        assert (a['exposure'][a['requested']>0]<=.30+1.e-10).all()
        fp=hashlib.sha256(x[:,1:3].astype('<i8').tobytes()).hexdigest()
        yield dict(dataset=r['dataset'],seed=r['seed'],method=r['method'],arm=arm,
                   joint=joint,cap=cap,strict_age=strict_age,returns=n,misses=lost,
                   idle=int((a['requested']==0).sum()),swaps=int(a['exchange'].sum()),
                   first=int(end+1) if arm=='repair' and end<T else 0,
                   **dict(zip(fields[8:],np.round(means,10))),mask_hash=fp)


def rows():
    bank=traces()
    for d in P['datasets']:
        for s in P['seeds']:
            key=f'{d}_{s}'
            first=s-P['seeds'].index(s)%3
            with zipfile.ZipFile(HERE/'results'/f'{d}_{first}.zip') as archive:
                meta=json.loads(archive.read(key+'.json'))
                with np.load(io.BytesIO(archive.read(key+'.npz'))) as f:
                    series=np.stack([bank[i][2][j:j+T+1] for i,j in f['windows']],axis=1)*1.e5
                    for r,x in zip(meta,f['trace']):
                        if r['method'] in METHODS and r['rule']=='strict':
                            assert (r['dataset'],r['seed'])==(d,s)
                            assert r['trace']==hashlib.sha256(x.tobytes()).hexdigest()
                            yield from pair(r,dict(zip(f['fields'],x.T)),series)


def main(write):
    if not __debug__:raise RuntimeError('Enable Python assertions.')
    if not CACHE.is_file():raise FileNotFoundError('Set CFLAC_RADIO to the local pinned NUWiNS ZIP.')
    rs=list(rows())
    assert len(rs)==144
    for method in METHODS:
        for arm in ('strict','repair'):
            g=[r for r in rs if r['method']==method and r['arm']==arm]
            assert len(g)==36
            print(method,arm,{k:sum(r[k] for r in g) for k in ('joint','strict_age','cap','returns','misses','idle','swaps')},
                  'runs with exchange',sum(r['swaps']>0 for r in g),'runs with miss',sum(r['misses']>0 for r in g))
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=rs[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rs)
    path=HERE/'results/repair.csv'
    if write:path.write_text(out.getvalue())
    else:assert path.read_text()==out.getvalue()
    print('Generated' if write else 'Verified',path.name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--write',action='store_true')
    main(parser.parse_args().write)
