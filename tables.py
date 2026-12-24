"""Produce editable tables from archived numerical output."""
from pathlib import Path
import pandas as pd
import json
cfg=json.load(open('protocol.json'))
a=pd.read_csv('results/summary.csv').set_index(['dataset','scenario','method'])
p=pd.read_csv('results/paired.csv').set_index(['dataset','scenario','metric','baseline'])
ds=cfg['datasets']
labels=dict(c10='CIFAR-10',c100='CIFAR-100',tiny='Tiny ImageNet')
def line(label,x): return label+' & '+' & '.join(x)+r' \\'
def save(fname,out): Path('results/'+fname+'.tex').write_text('\n'.join(out)+'\n')
out=[]; match=[]; gains=[]
for name in cfg['methods']:
    if name=='NoGuard':
        out.append(r'\midrule')
        match.append(r'\midrule')
    for sc,target in [('nominal',out),('matched',match)]:
        rows=[a.loc[d,sc,name] for d in ds]
        def val(d,r):
            z=f'{r.accuracy*100:.2f}'
            if name!='C-FedLAC':
                winner=p.loc[(d,sc,'accuracy',name),'winner']
                if winner=='C-FedLAC': z+=r'$^{+}$'
                if winner==name: z+=r'$^{-}$'
            return z
        target.append(line(name,[str(int(round(r.joint*12))) for r in rows]+[val(d,r) for d,r in zip(ds,rows)]+[f'{r.jain:.3f}' for r in rows]))
    if name in cfg['baselines']:
        r=[p.loc[d,'nominal','accuracy',name] for d in ds]
        gains.append(line(name,[f'{x.difference:+.2f} [{x.low:+.2f}, {x.high:+.2f}]' for x in r]))
save('main_table',out); save('control_table',match);save('gains',gains)
out=[]
for name in cfg['methods']:
    if name=='NoGuard':out.append(r'\midrule')
    r=[a.loc[d,'nominal',name] for d in ds]
    out.append(line(name,[f'{v.goodput:.2f}' for v in r]+[f'{v.energy:.2f}' for v in r]+[f'{v.passes:.2f}' for v in r]))
save('resource_table',out)
out=[]
for d in ds:
    for j,s in enumerate(cfg['scenarios']):
        r=a.loc[d,s,'C-FedLAC']
        out.append(line((labels[d] if j==0 else '')+' & '+s,[str(round(v*12)) for v in (r.five,r.service,r.hard,r.joint)]+[f'{r.accuracy*100:.2f}',f'{r.miss*100:.2f}',f'{r["empty"]*100:.2f}',f'{r.goodput:.2f}',f'{r.energy:.2f}']))
    if d!='tiny':out.append(r'\midrule')
save('scenarios',out)
x=pd.read_csv('results/continuation.csv').query('seed>=8101')
out=[]
for s,title in [('reserved','Reserved'),('head','Weights'),('shock','Shock')]:
    rows=x[x.arm==s].groupby(['method','continuation'],sort=False)
    for i,((name,flag),v) in enumerate(rows):
        out.append(line((title if not i else '')+' & '+name+(' + backup' if flag else ''),[str(int(v.joint.sum())),f'{v.goodput.mean():.2f}',f'{100*v["empty"].mean():.2f}']+[f'{100*v.loc[v.dataset==d,"accuracy"].mean():.2f}' for d in ds]))
    if s!='shock': out.append(r'\midrule')
save('recovery_table',out)
