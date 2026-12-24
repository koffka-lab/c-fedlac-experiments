"""Assemble numerical evidence from complete trajectory files. Run from the manuscript root."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pandas as pd
from pathlib import Path
import json,hashlib,argparse,zipfile,itertools
from extended.pressure import ARMS,TARGETS,SEEDS
from extended.tuning import DEV,GRID,select
from extended.replay import METHODS,SEEDS as CNN_SEEDS
DS=['c10','c100','tiny']
OUT=Path('extended/results')
SIGNS=np.array(list(itertools.product([-1.,1.],repeat=12)))
BOOT=np.random.default_rng(77009).multinomial(12,np.ones(12)/12,20000)
def archive(source,dest):
    """Deterministic ZIP entries in groups by dataset. Retain per-round data."""
    with zipfile.ZipFile(dest,'w') as z:
        for f in sorted(source):
            info=zipfile.ZipInfo(f.name)
            info.external_attr=0o644<<16
            z.writestr(info,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
def rows(folder,ds,seeds):
    a=[]
    for seed in seeds:
        k=folder/f'{ds}_{seed}'
        items=json.loads(k.with_suffix('.json').read_text())
        with np.load(k.with_suffix('.npz')) as b:
            arr=b['trace']
            assert len(arr)==len(items) and arr.shape[1]==100 and np.isfinite(arr).all()
            ledger=b['ledger'] if 'ledger' in b else None
            for i,r in enumerate(items):
                assert (r['dataset'],r['seed'])==(ds,seed)
                raw=arr[i].tobytes()+(ledger[i].tobytes() if ledger is not None else b'')
                assert hashlib.sha256(raw).hexdigest()==r['trace']
        a+=items
    return a
def save(a,name):
    a.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
def pair(table,arm,methods,metric,group,ds,family):
    v=table.pivot(index='seed',columns='method',values=metric)
    assert len(v)==12
    scale=100 if metric in ['accuracy','miss','joint','backup','idle'] else 1
    both=v[[arm]+methods].to_numpy()*scale
    diff=both[:,0:1]-both[:,1:]
    effect=diff.mean(0)
    raw=(np.abs(SIGNS@diff)>=np.abs(diff.sum(0))-1e-10).mean(0)
    lo,hi=np.quantile((BOOT@diff)/12,[.025,.975],axis=0)
    order=raw.argsort()
    padj=np.zeros(len(methods))
    padj[order]=np.minimum(1,np.maximum.accumulate(raw[order]*np.arange(len(order),0,-1)))
    flip=-1 if metric in ['energy','miss','excess_j','idle','backup'] else 1
    records=[]
    for j,alt in enumerate(methods):
        outcome=('identical' if np.all(np.abs(diff[:,j])<1e-12) else 'inconclusive')
        if padj[j]<=.05:outcome=arm if flip*effect[j]>0 else alt
        records.append(dict(experiment=group,dataset=ds,family=family,metric=metric,reference=arm,baseline=alt,
            mean=both[:,0].mean(),other=both[:,j+1].mean(),difference=effect[j],low=lo[j],high=hi[j],
            p=raw[j],p_holm=padj[j],winner=outcome))
    return records
def summarize(a,cols,metrics,name):
    b=a.groupby(cols,sort=False)
    out=b[metrics].agg(['mean','std'])
    out.columns=['_'.join(z) for z in out.columns]
    out['passes_joint']=b['joint'].sum()
    out['n']=b.size()
    save(out.reset_index(),name)
def main(parent):
    OUT.mkdir(exist_ok=True)
    cnn=parent/'cnn_jobs'; price=parent/'price_jobs'; tuned=parent/'tuned_jobs'
    cn=[];pr=[];dev=[];tests=[]
    chosen=json.loads((tuned/'choices.json').read_text())
    for ds in DS:
        for study,folder in [('cnn',cnn),('price',price),('tuned',tuned)]:
            entries=list(folder.glob(ds+'_*.*'))
            for part in range(2):
                subset=[f for f in entries if int(f.stem.split('_')[1])%2==part]
                archive(subset,OUT/f'{study}_{ds}_{part}.zip')
        cn+=rows(cnn,ds,CNN_SEEDS)
        pr+=rows(price,ds,SEEDS)
        rr=rows(tuned,ds,DEV)
        assert [select(rr,b) for b in TARGETS]==chosen[ds]
        dev+=rr
        for r in rows(tuned,ds,SEEDS):
            for b,val in zip(TARGETS,chosen[ds]):
                if r['coefficient']==val:
                    pr.append(dict(r,allowance=b,nominal=r['joint'],joint=int(r['joint'] and r['energy']<=b+1e-10),
                                   excess_j=max(0.,r['energy']-b),price=b*val))
    (OUT/'choices.json').write_text(json.dumps(chosen,indent=2))
    cn=pd.DataFrame(cn); pr=pd.DataFrame(pr)
    assert len(cn)==612 and len(pr)==756 and len(dev)==108
    assert not cn.duplicated(['dataset','seed','method']).any() and not pr.duplicated(['dataset','seed','method','allowance']).any()
    save(cn,'cnn_runs');save(pr,'price_runs');save(pd.DataFrame(dev),'calibration')
    cmetrics=['joint','accuracy','miss','energy','goodput','jain','backup','idle']
    pmetrics=['joint','accuracy','excess_j','energy','goodput','jain','passes']
    for ds in DS:
        x=cn.query('dataset==@ds')
        for metric in cmetrics:
            tests+=pair(x,'C-FedLAC',METHODS[1:12],metric,'LTE',ds,'primary')
            tests+=pair(x,'C-FedLAC',METHODS[12:],metric,'LTE',ds,'sensitivity')
        for b in TARGETS:
            z=pr.query('dataset==@ds and allowance==@b')
            for metric in pmetrics:
                tests+=pair(z,'Feedback',ARMS[1:]+['Calibrated'],metric,'budget'+str(b),ds,'pressure')
    summarize(cn,['dataset','method'],cmetrics,'cnn_summary')
    summarize(pr,['allowance','dataset','method'],pmetrics,'price_summary')
    tests=pd.DataFrame(tests)
    assert len(tests)==762
    save(tests,'contrasts')
    print('Calibrated per-J coefficients',chosen)
    for ds in DS:
        cc=cn[cn.dataset==ds].pivot(index='seed',columns='method',values='model')
        print(ds,'no dual same models',(cc['C-FedLAC']==cc.NoDual).sum())
    print(cn.groupby('method').joint.sum())
    print(pr.groupby(['allowance','method'])[['joint','energy','passes','goodput','price']].mean().round(4))
    print(tests.query('experiment=="LTE" and family=="primary" and metric in ["joint","accuracy","energy","jain"]').pivot(index='baseline',columns=['metric','dataset'],values='winner').to_string())
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--parent',type=Path,default=Path('..'))
    main(ap.parse_args().parent)
