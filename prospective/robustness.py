"""Further independent checks on concurrent traces, primary tests and aggregate outcomes."""
import argparse, csv, json, math
from pathlib import Path
from zipfile import ZipFile
from io import TextIOWrapper
import numpy as np
from prospective.design import P,windows,heldout
from extended.radio import traces

ROOT=Path('prospective/results')

def check():
    radio={}
    for mode in P['modes']:
        bank=heldout() if mode=='5g' else [t[2] for t in traces()]
        samples, unique=[],set()
        for s in P['seeds']:
            obs,prior=windows(mode,s)
            rng=np.random.default_rng(740000+s)
            runs=rng.permutation(len(bank))[:50]
            assert len(set(runs))==50
            unique.update(runs)
            for j,index in enumerate(runs):
                x=bank[index]
                n=math.floor(.8*len(x)) if mode in ['warm','cold'] else 101
                t=int(rng.integers(0,len(x)-n+1))
                sizes=np.full(101,n//101)
                sizes[:n%101]+=1
                off=np.r_[0,sizes.cumsum()]+t
                rates=np.add.reduceat(x[t:t+n],off[:-1]-t)/sizes*1e5
                assert np.allclose(rates[1:],obs[:,j],rtol=1e-12,atol=0)
                assert math.isclose(prior[j],4e6 if mode=='cold' else rates[0],rel_tol=1e-12)
            if mode=='cold':assert np.array_equal(windows('warm',s)[0],obs)
            samples.append(obs)
        vals=np.asarray(samples)
        radio[mode]=dict(unique_sources=len(unique),segments=len(samples)*50,
                    client_slots=int(vals.size),zero_slots=int(np.sum(vals==0)),
                    p05_mbps=float(np.quantile(vals/1e5,.05)),median_mbps=float(np.median(vals/1e5)))
    with ZipFile(ROOT/'runs.zip') as z:
        rows=list(csv.DictReader(TextIOWrapper(z.open('runs.csv'))))
    idx={(r['mode'],r['dataset'],int(r['seed']),r['method']+'/'+r['rule']):r for r in rows}
    assert len(idx)==len(rows)==2064
    for k,r in idx.items():
        base=int(r['lost'])==0 and int(r['deliveries'])>=500 and int(r['five'])==1
        assert int(r['joint'])==base and int(r['cap'])==(base and float(r['joules'])<=375+1e-8)
        if r['rule']!='waive':assert int(r['breach_on_request'])==0
    tests=list(csv.DictReader((ROOT/'paired.csv').open()))
    # Independent enumeration of all 65,536 label reversals per comparison.
    signs=2*((np.arange(1<<16)[:,None]>>np.arange(16))&1)-1
    probs=[]
    for t in tests:
        series=[]
        for a in [t['reference'],t['comparison']]:
            series.append(np.array([int(idx['warm',t['dataset'],s,a][t['metric']]) for s in P['seeds']]))
        d=series[0]-series[1]
        p=float((np.abs(signs@d)>=abs(d.sum())).mean())
        assert float(t['p'])==p
        probs.append(p)
    for i,r in enumerate(tests):
        m=max(p*sum(q>=p for q in probs) for p in probs if p<=probs[i])
        assert min(m,1)==float(r['holm'])
    details={}
    for r in csv.DictReader((ROOT/'summary.csv').open()):
        if r['dataset']!='all': continue
        m,arm=r['mode'],r['arm']
        g=[v for k,v in idx.items() if k[0]==m and k[3]==arm]
        assert len(g)==48
        assert sum(int(v['joint']) for v in g)==int(r['joint'])
        assert sum(int(v['cap']) for v in g)==int(r['cap'])
        assert sum(int(v['joint']) and not int(v['age_breach']) for v in g)==int(r['joint_and_no_age_breach'])
        assert math.isclose(sum(float(v['joules']) for v in g)/sum(int(v['deliveries']) for v in g),float(r['joules_delivery']))
        passing=[v for v in g if int(v['cap'])]
        details[m+' '+arm]=dict(cap_passes=len(passing),
                  longest_wait_passing=max((int(v['wait_max']) for v in passing),default=None),
                  max_age_passing=max((float(v['age_peak']) for v in passing),default=None))
    return dict(radio=radio,point_estimates=details,label_swaps=len(probs)*(1<<16))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    path=ROOT/'robustness.json'
    s=json.dumps(check(),sort_keys=True,indent=2)+'\n'
    if p.parse_args().write:path.write_text(s)
    else:assert s==path.read_text()
    print('Checked windows, endpoints and every paired label reversal.')
