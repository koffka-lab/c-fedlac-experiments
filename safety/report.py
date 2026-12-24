"""Recompute the original screen, the intervention and paired tests."""
from safety.run import P,validate,chk,sim
from extended.summary import archive, pair
from pathlib import Path
from tempfile import TemporaryDirectory
import json,hashlib,zipfile,argparse
import numpy as np
import pandas as pd

ROOT=Path('safety/results')
def audit(row,t):
    assert t.shape==(100,18) and np.isfinite(t).all()
    assert hashlib.sha256(t.tobytes()).hexdigest()==row['trace']
    cpu,tx,work,rem,lag,real=chk.resources(row['seed'])
    rem=rem.copy()
    sent,arrivals,prop=[chk.bits(t[:,i]) for i in (14,15,16)]
    age=np.zeros(50,int);count=np.zeros(50,int)
    spent=0;uses=0
    p={10:64634,100:73364,200:83064}[chk.C[row['dataset']]]*4/1e6
    base=.34188+p/5
    for j in range(100):
        sec=8e6*p/lag[j]
        avail=rem>=.5
        order=np.argsort(-age,kind='stable')
        alt=np.zeros(50,bool);alt[order[avail[order]][:6]]=True
        def fits(x):
            du=sec[x].sum()/10
            cap=.08+1.15*(cpu[j,x]*work[x]+tx[x]*du)
            return x.sum()==6 and avail[x].all() and (rem[x]>=cap).all() and cap.sum()<=15 and (base+1.15*(cpu[j,x]+du)<=3).all()
        def debt(x):return np.maximum(age[~x]-7,0).sum()
        x=prop[j]
        change=not (fits(x) and debt(x)<=120)
        assert change==t[j,12]
        if change:
            x=alt
            if not fits(x):x=np.zeros(50,bool)
            elif debt(x)>120:
                # Explicit oldest-first rollout, independent of the closed form.
                v=(age+1)*(~x)
                least=spent+np.maximum(v-8,0).sum()
                for _ in range(min(9,99-j)):
                    v+=1;v[np.argsort(-v,kind='stable')[:6]]=0
                    least+=np.maximum(v-8,0).sum()
                if least>12000:x=np.zeros(50,bool)
                else:uses+=1
        assert np.array_equal(sent[j],x)
        age=(age+1)*(~x)
        debt_j=np.maximum(age-8,0).sum();spent+=debt_j
        air=sec[x].sum()/10*lag[j]/real[j]
        demand=(.08+air*tx+work*cpu[j])*x
        completion=x*(base+air+cpu[j])
        success=x & (completion<=3) & (demand<=rem)
        assert np.array_equal(success,arrivals[j])
        charge=np.minimum(demand,rem);rem-=charge
        count+=success
        jain=count.sum()**2/max(1,50*count.dot(count))
        expected=[j+1,x.sum(),success.sum(),int(x.sum()>success.sum()),(int(x.any())+x.sum())*p,
            max(0,completion.max()/3-1),charge.sum(),debt_j/400,.03*success.sum(),jain,completion.max()]
        np.testing.assert_allclose(t[j,[0,1,2,3,4,5,6,7,8,9,13]],expected,atol=1e-10,rtol=0)
    assert row['five']==int((t[:,4:9].mean(0)<=chk.CAP+1e-10).all())
    assert row['joint']==int(row['five'] and t[:,2].sum()>=500 and not t[:,3].any())
    for k in ['goodput','energy','exposure','miss']:
        assert abs(row[k]-t[:,chk.F.index(k)].mean())<1e-10
    assert abs(row['jain']-jain)<1e-12 and abs(row['idle']-(t[:,1]==0).mean())<1e-12
    return uses

def generate(out,dest):
    validate()
    rows=[]
    for ds in P['datasets']:
        for seed in P['seeds']:
            base=out/f'{ds}_{seed}'
            rr=json.loads(base.with_suffix('.json').read_text())
            with np.load(base.with_suffix('.npz')) as z:
                assert list(z['fields'])==chk.F and len(z['trace'])==len(rr)==6
                for j,r in enumerate(rr):
                    assert (r['dataset'],r['seed'],r['method'],r['rule'])==(ds,seed,P['methods'][j//2],['strict','mean'][j%2])
                    t=z['trace'][j]
                    if j%2==0:
                        chk.verify(r,t);uses=0
                    else:
                        uses=audit(r,t)
                        orig=z['trace'][j-1]
                        diff=np.where((orig!=t).any(1))[0]
                        if len(diff):
                            i=diff[0]
                            assert uses and orig[i,1]==0 and t[i,7]>.3 and t[i,1]==6 and orig[i,16]==t[i,16]
                        else:assert uses==0 and rr[j-1]['model']==r['model']
                    rows.append(dict(r,exceptions=uses))
        for i in [0,1]:
            archive([f for f in out.glob(ds+'_*.*') if int(f.stem.split('_')[1])%2==i],dest/f'{ds}_{i}.zip')
    df=pd.DataFrame(rows)
    df.to_csv(dest/'runs.csv',float_format='%.12g',index=False)
    tests=[]
    for metric in P['metrics']:
        a=[]
        for ds in P['datasets']:
            for m in P['methods']:
                table=df[(df.dataset==ds)&(df.method==m)].drop(columns='method').rename(columns={'rule':'method'})
                r=pair(table,'mean',['strict'],metric,'age',ds,m)[0]
                r['policy']=m
                a.append(r)
        raw=np.array([r['p'] for r in a])
        for r in a:
            r['p_holm9']=min(1,max(float(p)*sum(raw>=p) for p in raw if p<=r['p']))
            del r['p_holm']
            if r['p_holm9']>.05 and r['winner']!='identical':r['winner']='inconclusive'
        tests+=a
    v=pd.DataFrame(tests)
    v.to_csv(dest/'paired.csv',index=False,float_format='%.12g')
    print(v[v.metric=='joint'][['dataset','policy','mean','other','difference','p_holm9']].to_string(index=False))
    print(df.groupby(['method','rule'])[['joint','goodput','jain','energy','idle','accuracy','exceptions']].mean().to_string())
    print('crossed',df[df.exceptions>0].groupby('method').size().to_dict())
    print('216 trials verified.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=Path)
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        if args.record:
            assert args.jobs
            ROOT.mkdir(exist_ok=True)
            generate(args.jobs,ROOT)
        else:
            if not args.jobs:
                args.jobs=dest/'jobs';args.jobs.mkdir()
                for f in ROOT.glob('*.zip'):
                    with zipfile.ZipFile(f) as z:
                        assert z.testzip() is None
                        for n in z.namelist():
                            assert Path(n).name==n and not (args.jobs/n).exists()
                            (args.jobs/n).write_bytes(z.read(n))
            generate(args.jobs,dest)
            assert {f.name for f in ROOT.iterdir()}=={f.name for f in dest.iterdir() if f.is_file()}
            for f in ROOT.iterdir():assert f.read_bytes()==(dest/f.name).read_bytes(),f.name
