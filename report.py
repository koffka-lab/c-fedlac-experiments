"""Build a readable scorecard directly from the paired test outputs."""
from pathlib import Path
import json
import pandas as pd
a=pd.read_csv('results/summary.csv').set_index(['scenario','method','dataset'])
p=pd.read_csv('results/paired.csv').set_index(['scenario','baseline','metric','dataset'])
cfg=json.load(open('protocol.json'))
datasets=cfg['datasets']
mnames={'PPO-L':'PPO-Lagrangian','FedPPO':'FedPPO adaptation','Hu':'Hu adaptation','ELCS':'ELCS proxy','Hermes':'Hermes proxy','FedCS':'FedCS ranking','Oort':'Oort ranking','Random':'Random','Rotation':'Rotation','MaxAge':'MaxAge','UniformMenu':'UniformMenu'}
title={'nominal':'12-second deadline with a reserved packet','matched':'Six requests, one pass and age repair','exact':'Exact service reports','tight':'Eight-second deadline','shock':'Battery and service shock','overload':'Incompatible traffic budget'}
rows=['# Which scheduler won?', '',
'Each cell lists **CIFAR-10 / CIFAR-100 / Tiny ImageNet** in that order.',
'','**C** means C-FedLAC won, **B** means the named comparator won, **=** means all 12 paired observations were identical, and **?** means the adjusted test was inconclusive. Larger accuracy, joint attainment, successful-update fairness and deliveries are preferred. Lower energy and fewer missed rounds are preferred. A policy can conserve energy by declining service, so read these outcomes together.',
'','Tests use two-sided sign flips and Holm adjustment across eleven baselines within each scenario, dataset and endpoint. The primary endpoint is nominal joint attainment. Other results are secondary or exploratory. A win over a proxy is specific to the proxy. The nominal design allows different amounts of training. The six-client design also changes exposure handling.',
'','[Effect sizes, intervals and adjusted p-values](results/paired.csv) · [Full numerical summaries](results/summary.csv) · [Individual runs](results/runs.csv)','']
for s in ['nominal','matched','exact','tight','shock','overload']:
    rows+=['## '+title[s],'']
    methods=cfg['baselines']
    rows+=['| Comparator | Joint | Accuracy | Fairness | Energy | Misses | Deliveries |','|---|---|---|---|---|---|---|']
    for m in methods:
        cells=[]
        for metric in ['joint','accuracy','jain','energy','miss','goodput']:
            cells.append(' / '.join({'C-FedLAC':'C',m:'B','identical':'=','inconclusive':'?'}[p.loc[s,m,metric,d].winner] for d in datasets))
        rows.append('| '+' | '.join([mnames[m]]+cells)+' |')
    rows+=['','| Scheduler | Joint out of 36 | Held-out accuracy (%) | Deliveries per round | Joules per round |','|---|---:|---|---|---|']
    for m in ['C-FedLAC']+methods:
        vals=[a.loc[s,m,d] for d in datasets]
        rows.append('| '+' | '.join([mnames.get(m,m),str(round(sum(v.joint for v in vals)*12))]+[' / '.join(f'{v[k]*scale:.2f}' for v in vals) for k,scale in [('accuracy',100),('goodput',1),('energy',1)]])+' |')
    rows+=['','Counts out of 36 are descriptive. The same 12 radio seeds recur across datasets.','']
Path('Comparisons.md').write_text('\n'.join(rows)+'\n')
