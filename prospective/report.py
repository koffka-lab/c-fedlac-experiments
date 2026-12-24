"""Generate or verify the complete prospective comparison, with independent audits."""
from collections import Counter
from hashlib import sha256
from io import BytesIO, StringIO
import argparse, csv, json, math
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np
from prospective.check import audit,metrics,FIELDS
from prospective.design import P

ROOT=Path('prospective/results')
TASKS=P['datasets']

def archive(items):
    out=BytesIO()
    with ZipFile(out,'w') as z:
        for k,v in items:
            info=ZipInfo(k,(2026,12,23,0,0,0))
            z.writestr(info,v,compress_type=ZIP_DEFLATED,compresslevel=6)
    return out.getvalue()


def discover(jobs,write,repeat=False):
    """Round traces per task and mode. Compare decoded arrays to tolerate ZIP metadata."""
    for mode,arms in P['modes'].items():
        for ds in TASKS:
            for lo in [0,8]:
                if repeat and lo:continue
                dest=ROOT/f'{mode}_{ds}_{lo//8}.zip'
                seeds=P['seeds'][lo:lo+(1 if repeat else 8)]
                names=[f'{mode}_{ds}_{s}' for s in seeds]
                if write:
                    dest.write_bytes(archive((k+ext,(jobs/(k+ext)).read_bytes())
                                              for k in names for ext in ('.json','.npz')))
                with ZipFile(dest) as z:
                    if not repeat:assert sorted(z.namelist())==sorted(k+ext for k in names for ext in ('.json','.npz'))
                    for s,k in zip(seeds,names):
                        rows=json.loads(z.read(k+'.json'))
                        with np.load(BytesIO(z.read(k+'.npz'))) as x:
                            assert list(x['fields'])==FIELDS
                            traces=x['trace']
                        if jobs:
                            assert rows==json.loads((jobs/(k+'.json')).read_text()),k
                            with np.load(jobs/(k+'.npz')) as x:
                                assert list(x['fields'])==FIELDS and np.array_equal(traces,x['trace']),k
                        assert len(rows)==len(traces)==len(arms)
                        assert [r['method']+'/'+r['rule'] for r in rows]==arms
                        assert all((r['dataset'],r['seed'],r['mode'])==(ds,s,mode) for r in rows)
                        yield rows,traces


def csvdata(rows):
    f=StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def exact(b,c):
    n=b+c
    return min(1.,2*sum(math.comb(n,i) for i in range(min(b,c)+1))/2**n)


def comparisons(rows):
    # The family was fixed before the CNN jobs. Shared seeds do not enter as 48 independent draws.
    idx={(r['dataset'],r['seed'],r['method']+'/'+r['rule']):r for r in rows if r['mode']=='warm'}
    tests=[]
    for a,b,metric in P['primary_contrasts']:
        for ds in TASKS:
            x,y=(np.array([idx[ds,s,arm][metric] for s in P['seeds']]) for arm in (a,b))
            win=int((x>y).sum()); loss=int((x<y).sum())
            # Pointwise paired bootstrap for the probability difference, descriptive.
            boot=np.random.default_rng(8675309).choice(x-y,size=(20000,len(x))).mean(1)
            l,h=np.quantile(boot,[.025,.975])
            tests.append(dict(reference=a,comparison=b,metric=metric,dataset=ds,
                n=len(x),reference_pass=x.sum(),other_pass=y.sum(),won_pairs=win,lost_pairs=loss,
                difference_pp=100*(x-y).mean(),low_pp=100*l,high_pp=100*h,p=exact(win,loss)))
    assert len(tests)==21
    adjusted=0.
    for k,r in enumerate(sorted(tests,key=lambda r:r['p'])):
        adjusted=min(1.,max(adjusted,(len(tests)-k)*r['p']))
        r['holm']=adjusted
        r['winner']=('unresolved' if adjusted>.05 else
                     (r['reference'] if r['difference_pp']>0 else r['comparison']))
    return tests


def summaries(rows):
    out=[]
    for mode,arms in P['modes'].items():
        for arm in arms:
            for ds in ['all',*TASKS]:
                a=[r for r in rows if r['mode']==mode and r['method']+'/'+r['rule']==arm and
                   (ds=='all' or r['dataset']==ds)]
                n=len(a)
                assert n==(48 if ds=='all' else 16)
                tot=lambda col:sum(r[col] for r in a)
                mean=lambda col:tot(col)/n
                med=lambda col:np.median([r[col] for r in a])
                served=[r for r in a if r['deliveries']]
                out.append(dict(mode=mode,arm=arm,dataset=ds,n=n,joint=tot('joint'),cap=tot('cap'),
                    energy_pass=sum(r['energy']<=P['budget']+1e-10 for r in a),
                    accuracy=100*mean('accuracy'),jain=mean('jain'),joules_round=mean('energy'),
                    joules_delivery=tot('joules')/tot('deliveries') if tot('deliveries') else None,
                    mean_run_ratio=np.mean([r['per_return'] for r in served]) if served else None,
                    unserved=n-len(served),goodput=mean('goodput'),idle=mean('idle'),
                    peak_wait=max(r['wait_max'] for r in a),median_max=med('wait_max'),
                    median_p95=med('wait95'),alarm_runs=sum(r['alarms']>0 for r in a),
                    changed_runs=sum(r['changed']>0 for r in a),alarms=tot('alarms'),
                    changes=tot('changed'),swaps=tot('swaps'),over_age=tot('age_breach'),
                    joint_and_no_age_breach=sum(int(r['joint'] and not r['age_breach']) for r in a),
                    breach_on_request=tot('breach_on_request'),
                    mean_age_failed=tot('age_failure'),floor_failed=tot('floor_failure'),
                    missed_runs=sum(r['lost']>0 for r in a),lost=tot('lost'),first_lost=tot('initial_lost')))
    return out


def build(jobs,write,repeat):
    if write:
        assert jobs and not repeat
        ROOT.mkdir(exist_ok=True)
    totals=Counter()
    records=[]
    pairs=[]
    for rows,traces in discover(jobs,write,repeat):
        seen={}
        for r,x in zip(rows,traces):
            totals.update(audit(r,x))
            records.append({**r,**metrics(x)})
            seen[r['method']+'/'+r['rule']]=(r,x)
        if rows[0]['mode']=='warm':
            r0,x0=seen['Static4/strict']
            r1,x1=seen['Init4/strict']
            assert np.array_equal(x0,x1) and r0['model']==r1['model']
        for arm,(r,x) in seen.items():
            if r['rule']=='strict':continue
            base,y=seen[r['method']+'/strict']
            diff=np.flatnonzero((x[:,14]!=y[:,14]))
            if len(diff):
                i=int(diff[0])
                assert np.array_equal(x[:i,:18],y[:i,:18])  # ignore alarm bookkeeping
                if r['rule']=='waive':
                    assert y[i,1]==0 and x[i,1]==6 and x[i,7]>.3
                else:
                    assert x[i,18]==y[i,14] and x[i,20]>0
            else:assert r['model']==base['model']
            pairs.append(dict(mode=r['mode'],dataset=r['dataset'],seed=r['seed'],arm=arm,
                first_dispatch_difference=int(diff[0])+1 if len(diff) else 0,
                strict_joint=base['joint'],joint=r['joint'],strict_cap=base['cap'],cap=r['cap'],
                strict_peak=y[:,7].max(),peak=x[:,7].max()))
    print(dict(totals),flush=True)
    if repeat:
        assert totals['runs']==129
        return
    assert totals['runs']==2064 and totals['rounds']==206400
    tests=comparisons(records)
    summary=summaries(records)
    totals.update(initialized_matches=48,primary_tests=len(tests),
                  significant=sum(t['holm']<=.05 for t in tests))
    for name,buf in [('runs.zip',archive([('runs.csv',csvdata(records))])),
                     ('paired.csv',csvdata(tests)),('summary.csv',csvdata(summary)),
                     ('changes.csv',csvdata(pairs)),
                     ('audit.json',(json.dumps(dict(totals),sort_keys=True,indent=2)+'\n').encode())]:
        dest=ROOT/name
        if write:dest.write_bytes(buf)
        elif name=='runs.zip':
            with ZipFile(dest) as a, ZipFile(BytesIO(buf)) as b:assert a.read('runs.csv')==b.read('runs.csv')
        else:assert dest.read_bytes()==buf,name
    print('Recomputed and checked all service outcomes, matched controls and primary tests.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=Path)
    p.add_argument('--write',action='store_true')
    p.add_argument('--repeat',action='store_true')
    a=p.parse_args()
    assert not a.repeat or a.jobs
    build(a.jobs,a.write,a.repeat)
