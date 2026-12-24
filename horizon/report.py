"""Build or audit the long-horizon archive, network accounting and paired tests."""
from horizon.run import PLAN, setup, validate, arms, check, calibrate
from extended.summary import archive, pair
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,itertools,hashlib,json,zipfile
import numpy as np
import pandas as pd

ROOT=Path('horizon/results')
DS=PLAN['datasets']
M=PLAN['arms']
OTHERS=[x for x in M if x!='Feedback']
METRICS=PLAN['metrics']
ORDER=['Rotation','C-FedLAC','Feedback','Fixed6','Calibrated']

def holm(ps):
    return [min(1,max(q*sum(x>=q for x in ps) for q in ps if q<=p)) for p in ps]

def paired(df):
    tests=[]
    for metric in METRICS:
        tmp=[]
        for ds in DS:
            sub=df[df.dataset==ds].copy()
            # pair() scales accuracy and failure fractions to percentage points.
            if metric=='base_joint':sub[metric]*=100
            block=pair(sub,'Feedback',OTHERS,metric,'long',ds,'400 rounds')
            for row in block:
                v=sub.pivot(index='seed',columns='method',values=metric)
                delta=np.array(v.Feedback-v[row['baseline']])
                if metric in ['accuracy','joint','miss']:delta*=100
                # Independent enumeration by subset sums, no matrix product.
                sums=np.array([0.])
                for x in delta:sums=np.hstack([sums+x,sums-x])
                p=(np.abs(sums)>=abs(delta.sum())-1e-10).mean()
                assert abs(p-row['p'])<1e-12
                assert abs(row['difference']-delta.mean())<1e-8
                if metric=='testloss' and row['p_holm']<=.05:
                    row['winner']='Feedback' if delta.mean()<0 else row['baseline']
            np.testing.assert_allclose(holm([r['p'] for r in block]),[r['p_holm'] for r in block],atol=1e-12)
            tmp+=block
        for r,q in zip(tmp,holm([r['p'] for r in tmp])):
            r['p_holm12']=q
        tests+=tmp
    assert len(tests)==96
    return pd.DataFrame(tests)

def make(out,dest):
    validate()
    chosen=calibrate(out)
    assert chosen==json.loads((out/'selection.json').read_text())
    (dest/'selection.json').write_text(json.dumps(chosen,indent=2)+'\n')
    ans=[];new=rounds=offers=returned=0
    for phase,h in [('dev',100),('test',400)]:
        setup(h)
        for ds in DS:
            alt=chosen['choices'][ds]
            for i in [0,1]:
                files=[]
                for seed in PLAN[phase][i::2]:
                    key=f'{ds}_{seed}'
                    j,n=out/(key+'.json'),out/(key+'.npz')
                    files.extend([j,n])
                    a=json.loads(j.read_text())
                    with np.load(n,allow_pickle=False) as b:
                        assert list(b['names'])==[r['method'] for r in a]==(['Static2','Static4','Static8'] if phase=='dev' else arms(alt))
                        assert len(b['trace'])==len(a)
                        for r,t in zip(a,b['trace']):
                            assert (r['dataset'],r['seed'])==(ds,seed)
                            assert check(r,t)==(r['base_pass'],r['cap_pass'])
                            offers+=int(t[:,1].sum()); returned+=int(t[:,2].sum())
                            rounds+=h;new+=1
                            if phase=='dev':continue
                            r['service500']=r.pop('joint')
                            r['joint']=r.pop('cap_pass')
                            r['base_joint']=r.pop('base_pass')
                            if r['method'].startswith('Static'):r['method']='Calibrated'
                            r['cap_only']=int(r['energy']<=3.75+1e-10)
                            r['failed_uploads']=int((t[:,1]-t[:,2]).sum())
                            r['delivered']=int(t[:,2].sum())
                            ans.append(r)
                            if alt==6 and r['method']=='Fixed6':ans.append(dict(r,method='Calibrated'))
                archive(files,dest/f'{phase}_{ds}_{i}.zip')
    a=pd.DataFrame(ans).drop(columns=['service500'])
    assert len(a)==180 and not a.duplicated(['dataset','seed','method']).any()
    a=a.sort_values(['dataset','seed','method'])
    t=paired(a)
    table=[]
    for k in ORDER:
        f=a[a.method==k]
        vals=[f[f.dataset==d].accuracy.mean()*100 for d in DS]
        table.append(' & '.join([k,str(f.base_joint.sum()),str(f.cap_only.sum()),str(f.joint.sum()),
                 *[f'{x:.2f}' for x in vals],f'{f.energy.mean():.3f}',f'{f.goodput.mean():.3f}',f'{f.jain.mean():.3f}'])+r' \\')
    (dest/'table.tex').write_text('\n'.join(table)+'\n')
    a.to_csv(dest/'runs.csv',index=False,float_format='%.12g')
    t.to_csv(dest/'paired.csv',index=False,float_format='%.12g')
    g=a.groupby(['dataset','method'])[METRICS].agg(['mean','std'])
    g.columns=['_'.join(x) for x in g.columns]
    g.to_csv(dest/'summary.csv',float_format='%.12g')
    audit=dict(new_trainings=new,rounds=rounds,attempts=offers,successful_returns=returned,
        rows_400=len(a),new_paired_contrasts=len(t),plan_sha256=hashlib.sha256(Path('horizon/plan.json').read_bytes()).hexdigest(),
        scope='Recomputed radio and battery outcomes from proposal masks and seeds. Verified trace digests, calibration choices and paired probabilities. No re-training in this audit.')
    (dest/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit);print('\n'.join(table))
    print(t.pivot(index=['metric','dataset'],columns='baseline',values='winner').to_string())

def unpack(dest):
    for f in sorted(ROOT.glob('*.zip')):
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None
            for name in z.namelist():
                assert Path(name).name==name and not (dest/name).exists()
                (dest/name).write_bytes(z.read(name))
    (dest/'selection.json').write_bytes((ROOT/'selection.json').read_bytes())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=Path)
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        if args.record:
            assert args.jobs
            ROOT.mkdir(exist_ok=True)
            make(args.jobs,ROOT)
        else:
            if args.jobs is None:
                args.jobs=folder/'jobs';args.jobs.mkdir()
                unpack(args.jobs)
            make(args.jobs,folder)
            assert {f.name for f in folder.iterdir() if f.is_file()}=={f.name for f in ROOT.iterdir()}
            for f in ROOT.iterdir():assert f.read_bytes()==(folder/f.name).read_bytes(),f.name
            print('Verified all summaries and trajectory archives.')
