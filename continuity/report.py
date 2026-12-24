"""Reconstruct every arm from the archived CPU experiments or compare new jobs."""
from collections import Counter
from pathlib import Path
import argparse,csv,io,json,math,zipfile,hashlib
import numpy as np
from continuity.audit import audit,metrics,P,FIELDS,H,windows

ROOT=Path('continuity/results')

def raw(data,key):
    return {ext:(data/(key+'.'+ext)).read_bytes() for ext in ('json','npz')}

def archive(jobs):
    ROOT.mkdir(exist_ok=True)
    for d in P['datasets']:
        for first in P['seeds'][::3]:
            with zipfile.ZipFile(ROOT/f'{d}_{first}.zip','w') as f:
                for s in range(first,first+3):
                    key=f'{d}_{s}'
                    for ext,b in raw(jobs,key).items():
                        info=zipfile.ZipInfo(key+'.'+ext,(2026,12,23,0,0,0))
                        f.writestr(info,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)

def csvbytes(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()

def compare(rows):
    idx={(r['dataset'],r['seed'],r['method']+'/'+r['rule']):r for r in rows}
    m=len(P['seeds'])
    signs=2*((np.arange(2**m)[:,None]>>np.arange(m))&1)-1
    tests=[]
    pairs=[('strict_age',a+'/ahead',a+'/'+b) for a in ['ELCS','FedCSGreedy'] for b in ['one','waive']]
    pairs += [('cap','Feedback/strict',b+'/strict') for b in ['C-FedLAC','Static4']]
    for d in P['datasets']:
        for k,a,b in pairs:
            x,y=[np.array([idx[d,s,arm][k] for s in P['seeds']]) for arm in [a,b]]
            delta=x-y
            win=int((delta>0).sum())
            loss=int((delta<0).sum())
            n=win+loss
            p=min(1.,2*sum(math.comb(n,i) for i in range(min(win,loss)+1))/2**n)
            assert p==np.mean(np.abs(signs@delta)>=abs(delta.sum()))
            tests.append(dict(dataset=d,endpoint=k,left=a,right=b,n=m,left_pass=x.sum(),
                right_pass=y.sum(),wins=win,losses=loss,ties=m-n,p=p))
    assert len(tests)==18
    adj=0.
    for j,t in enumerate(sorted(tests,key=lambda t:t['p'])):
        adj=min(1.,max(adj,t['p']*(len(tests)-j)))
        t['holm']=adj
    return tests

def summarise(rows):
    out=[]
    for arm in P['arms']:
        for d in ['all']+P['datasets']:
            sub=[r for r in rows if r['method']+'/'+r['rule']==arm and d in ['all',r['dataset']]]
            def col(name):
                return np.array([r[name] for r in sub])
            v=dict(arm=arm,dataset=d,n=len(sub))
            for k in ('joint','strict_age','cap','five','age_failure','floor_failure','breach_on_request','age_breach','lost','alarms','changed','swaps','low_pass','high_pass','high_unavailable','high_depleted'):
                v[k]=col(k).sum()
            v['miss_runs']=int((col('lost')>0).sum())
            for k in ('accuracy','goodput','idle','energy','jain','deliveries','exposure'):
                v[k]=col(k).mean()
            v['joules_delivery']=col('joules').sum()/col('deliveries').sum()
            v['median_p95']=np.median(col('wait95'))
            v['median_max']=np.median(col('wait_max'))
            v['peak_wait']=col('wait_max').max()
            out.append(v)
    return out

def run(a):
    for f,h in P['frozen'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    if a.write:
        assert a.jobs and not a.repeat
        archive(a.jobs)
    rows=[]
    counts=Counter()
    for d in P['datasets']:
        for s in (P['seeds'][:1] if a.repeat else P['seeds']):
            key=f'{d}_{s}'
            first=s-(s-P['seeds'][0])%3
            with zipfile.ZipFile(ROOT/f'{d}_{first}.zip') as f:
                rr=json.loads(f.read(key+'.json'))
                z=np.load(io.BytesIO(f.read(key+'.npz')))
            if a.jobs:
                new=raw(a.jobs,key)
                assert rr==json.loads(new['json']),key
                with np.load(io.BytesIO(new['npz'])) as check:
                    assert set(z.files)==set(check.files)
                    for k in z.files:
                        assert np.array_equal(check[k],z[k]),(key,k)
            assert np.array_equal(z['windows'],windows(s)[2]) and list(z['fields'])==FIELDS
            assert z['trace'].shape==(len(P['arms']),H,len(FIELDS))
            assert [r['method']+'/'+r['rule'] for r in rr]==P['arms']
            for r,x in zip(rr,z['trace']):
                assert (r['dataset'],r['seed'])==(d,s)
                extra,c=audit(r,x)
                counts.update(c)
                rows.append({**r,**metrics(x),**extra})
    if a.repeat:
        assert a.jobs and counts['runs']==36
        print('All 36 repeat runs matched, including weights digests and complete traces.')
        return
    assert counts['runs']==432 and counts['rounds']==172800
    tests=compare(rows)
    counts.update(tests=len(tests),reject=sum(t['holm']<=.05 for t in tests))
    out={'runs.csv':csvbytes(rows),'summary.csv':csvbytes(summarise(rows)),
         'paired.csv':csvbytes(tests),'audit.json':(json.dumps(counts,sort_keys=True,indent=2)+'\n').encode()}
    for file,b in out.items():
        if a.write:(ROOT/file).write_bytes(b)
        assert (ROOT/file).read_bytes()==b,file
    print('Full archive verified.',dict(counts))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=Path)
    p.add_argument('--write',action='store_true')
    p.add_argument('--repeat',action='store_true')
    run(p.parse_args())
