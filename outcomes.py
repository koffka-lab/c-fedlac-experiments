"""Summarize all primary-policy paired tests. No metric pooling or tie by rounding."""
from pathlib import Path
import pandas as pd
import json, sys
p=pd.read_csv('results/paired.csv')
c=json.load(open('protocol.json'))
o=[]
for scenario in c['scenarios']:
    for metric in c['measures']:
        for baseline in c['baselines']:
            v=p[(p.scenario==scenario)&(p.metric==metric)&(p.baseline==baseline)].set_index('dataset')
            assert set(v.index)==set(c['datasets']) and len(v)==3
            o.append([scenario,metric,baseline,*[v.loc[ds,'winner'] for ds in c['datasets']]])
s=pd.DataFrame(o,columns=['scenario','metric','baseline','CIFAR-10','CIFAR-100','Tiny ImageNet'])
b=s.to_csv(index=False).encode()
path=Path('results/winners.csv')
if '--check' in sys.argv:
    assert path.read_bytes()==b
else:
    path.write_bytes(b)
for scenario in ['nominal','matched']:
    for metric in ['joint','accuracy','jain','energy','miss','goodput']:
        v=s[(s.scenario==scenario)&(s.metric==metric)].values[:,3:]
        print(scenario,metric,dict(pd.Series(v.ravel()).value_counts()))
