"""Summarise every cell and produce reproducible paired contrasts. Run from comnet."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from experiment import CFG,COLUMNS
from itertools import product
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../work')
OUT=Path('results')
OUT.mkdir(exist_ok=True)
(OUT/'traces').mkdir(exist_ok=True)
signs=np.array(list(product([-1.,1.],repeat=len(CFG['seeds']))))
def holm(p):
    order=np.argsort(p)
    adjusted=np.empty(len(p))
    adjusted[order]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return adjusted
cells=[]; allrows=[]; pairs=[]; mechanisms=[]; trend=[]
for ds in CFG['datasets']:
    for sc in CFG['scenarios']:
        traces=[]; rows=[]
        for seed in CFG['seeds']:
            key=f'{ds}_{sc}_{seed}'
            x=json.loads((ROOT/(key+'.json')).read_text())
            assert [a['method'] for a in x]==CFG['methods']
            rows.extend(x)
            with np.load(ROOT/(key+'.npz')) as f: traces.append(f['trace'])
        tr=np.stack(traces)
        np.savez_compressed(OUT/'traces'/f'{ds}_{sc}.npz',values=tr,columns=COLUMNS,
                            methods=CFG['methods'],seeds=CFG['seeds'])
        v=pd.DataFrame(rows); allrows.extend(rows)
        means=v.groupby('method',sort=False).mean(numeric_only=True)
        for method in CFG['methods']:
            m=CFG['methods'].index(method)
            stats=dict(dataset=ds,scenario=sc,method=method)
            for metric in means.columns.drop('seed'):
                stats[metric]=means.loc[method,metric]
                stats[metric+'_sd']=v.loc[v.method==method,metric].std()
            stats['passes']=np.mean(tr[:,m,:,1]*tr[:,m,:,2])
            stats['useful_passes']=np.mean(tr[:,m,:,3]*tr[:,m,:,2])
            cells.append(stats)
            if method!='C-FedLAC':
                same=(v[v.method==method].fingerprint.values==v[v.method=='C-FedLAC'].fingerprint.values)
                eq=(tr[:,m,:,[2,16,17]]==tr[:,0,:,[2,16,17]]).all(axis=0)
                mechanisms.append(dict(dataset=ds,scenario=sc,method=method,same_models=int(same.sum()),
                    same_schedule_rounds=int(eq.sum()),total_rounds=int(eq.size)))
            for t in range(100):
                trend.append(dict(dataset=ds,scenario=sc,method=method,t=t+1,
                              **{COLUMNS[k]:tr[:,m,t,k].mean() for k in (1,3,4,7,8,10,11,12,13,14,15)}))
        for metric in CFG['measures']:
            scale=100 if metric in ['accuracy','joint','miss'] else 1
            table=v.pivot(index='seed',columns='method',values=metric).loc[CFG['seeds']]
            for family,comparison in [('main',CFG['baselines']),('ablations',['NoGuard','NoAge','NoDual'])]:
                diff=(table[['C-FedLAC']].values-table[comparison].values)*scale
                p=(np.abs(signs@diff)>=np.abs(diff.sum(axis=0))-1e-10).mean(axis=0)
                adj=holm(p)
                rng=np.random.default_rng(2910)
                boot=rng.multinomial(len(diff),np.full(len(diff),1/len(diff)),20000)@diff/len(diff)
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                for j,op in enumerate(comparison):
                    better=diff[:,j].mean()*(-1 if metric in ['miss','energy'] else 1)>0
                    same=(np.abs(diff[:,j])<1e-12).all()
                    winner=('identical' if same else 'inconclusive') if adj[j]>.05 else ('C-FedLAC' if better else op)
                    pairs.append(dict(dataset=ds,scenario=sc,metric=metric,baseline=op,family=family,
                        cf=table['C-FedLAC'].mean()*scale,other=table[op].mean()*scale,
                        difference=diff[:,j].mean(),low=lo[j],high=hi[j],p=p[j],p_holm=adj[j],winner=winner))
def save(rows,file):
    pd.DataFrame(rows).to_csv(OUT/file,index=False,float_format='%.12g')
save(cells,'summary.csv')
save(pairs,'paired.csv')
save(allrows,'runs.csv')
save(mechanisms,'mechanisms.csv')
pd.DataFrame(trend).to_csv(OUT/'curves.csv.gz',index=False,float_format='%.9g',compression={'method':'gzip','mtime':0})
print(len(allrows),'trajectories,',len(pairs),'paired contrasts,',len(cells),'cells')
