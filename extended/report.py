"""Generate camera-readable numerical tables and a per-baseline decision record."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd
import numpy as np
O=Path('extended/results')
cn=pd.read_csv(O/'cnn_runs.csv')
pr=pd.read_csv(O/'price_runs.csv')
pr["idle"]=pr["empty"]
tests=pd.read_csv(O/'contrasts.csv')
ds=['c10','c100','tiny']
methods=cn.method.unique()
labels=['C-FedLAC','PPO-L','FedPPO source','Hu histogram','ELCS proxy','Hermes proxy','FedCS greedy',
        'Oort source','Random','Rotation','MaxAge','UniformMenu','NoDual','FedPPO adapted',
        'Hu fixed','FedCS rank','Oort rank']
label=dict(zip(methods,labels))
prices=['Feedback','C-FedLAC','NoDual','ScoreOnly','Fixed2','Fixed6','Calibrated']
def line(values):
    return ' & '.join(map(str,values))+r' \\'+'\n'
def wr(path,txt):
    (O/(path+'.tex')).write_text(txt)
def key(name):
    return label.get(name,name)
def make_row(a,x,ref,method,metric='accuracy',marks=True):
    out=[]
    for d in ds:
        y=a[a.dataset==d][metric]
        sign=''
        if marks and method!=ref:
            r=x[(x.dataset==d)&(x.baseline==method)&(x.metric==metric)]
            assert len(r)==1
            w=r.winner.iat[0]
            if w==ref:sign='$^{+}$'
            if w==method:sign='$^{-}$'
        out.append(f'{100*y.mean():.2f}'+sign)
    return out
def grid(tab,op,ms,metrics):
    lines=['| Comparator | '+' | '.join(metrics)+' |','|---|'+'---|'*len(metrics)]
    for m in ms:
        a=[]
        for metric in metrics:
            z=tab[(tab.metric==metric)&(tab.baseline==m)].set_index('dataset')
            a.append(' / '.join({op:'R',m:'B','identical':'=','inconclusive':'?'}[z.at[d,'winner']] for d in ds))
        lines.append('| '+key(m)+' | '+' | '.join(a)+' |')
    return lines+['']
def values(a,ms):
    out=['| Policy | Joint /36 | Accuracy in % | J/round | Returns/round | Fairness | Idle % |',
         '|---|---:|---|---:|---:|---:|---:|']
    for m in ms:
        y=a[a.method==m]
        accuracy=' / '.join(f'{y[y.dataset==d].accuracy.mean()*100:.2f}' for d in ds)
        out.append(f'| {key(m)} | {y.joint.sum()} | {accuracy} | {y.energy.mean():.3f} | {y.goodput.mean():.3f} | {y.jain.mean():.3f} | {y.idle.mean()*100:.2f} |')
    return out+['']
t=tests[tests.experiment=='LTE']
main='';other=''
for j,m in enumerate(methods):
    a=cn[cn.method==m]
    r=line([key(m),a.joint.sum(),*make_row(a,t,'C-FedLAC',m),f'{a.energy.mean():.2f}',f'{a.goodput.mean():.2f}',f'{a.jain.mean():.3f}',f'{a.backup.mean()*100:.1f}',f'{a.idle.mean()*100:.1f}'])
    if j<12: main+=r
    else:other+=r
wr('cnn_table',main)
wr('secondary_table',other)
s=['# C-FedLAC under measured uplink variation','','Read each triple as **CIFAR-10 / CIFAR-100 / Tiny ImageNet**. **R** means the stated reference wins, **B** means the named comparator wins, **=** means all 12 paired observations are identical and **?** means no significant difference after Holm correction. Equal observations do not prove equivalence. A lower value is preferred for energy, misses, idle rounds and mean energy excess. Higher is preferred for the other columns.','','The joint counts pool 12 shared seeds on three datasets and are descriptive. A pass requires all five limits, at least 500 successful returns, and zero failed attempts in 100 rounds. Price tests add a mean energy ceiling. Accuracy uses the final held-out split. Read energy alongside deliveries because idling conserves energy.','','## CNN on LTE traces','','The reference is C-FedLAC. The first eleven contrasts use a single family per dataset and metric. The final five form a separate sensitivity family. See [adjusted tests and pointwise intervals](results/contrasts.csv), [run-level results](results/cnn_runs.csv), [selector documentation](native.md) and [Hu and proxy scope](lit.md).','']
s+=values(cn,methods)+grid(t,'C-FedLAC',methods[1:],['joint','accuracy','energy','goodput','jain','miss','idle'])
repair=pd.read_csv(O/'repair_runs.csv')
rtest=pd.read_csv(O/'repair_tests.csv')
s+=['## Four oldest clients plus two flexible slots','','Exploratory check on the two principal comparators with majority-idle rounds. C-FedLAC is the reference. Each of the three policies uses the reservation. [Paired tests](results/repair_tests.csv).','']
s+=values(repair,['C-FedLAC','ELCS','FedCSGreedy'])+grid(rtest,'C-FedLAC',['ELCS','FedCSGreedy'],['joint','accuracy','energy','goodput','jain','miss','idle'])
text=''
for m in prices:
    r=[m]
    for b in [7.5,9.,10.5]:
        a=pr[(pr.method==m)&(pr.allowance==b)]
        r+=[a.joint.sum(),f'{a.energy.mean():.2f}',f'{a.goodput.mean():.2f}']
    text+=line(r)
wr('price_table',text)
z=''
for b in [7.5,9.,10.5]:
    a=pr[pr.allowance==b]
    x=tests[tests.experiment=='budget'+str(b)]
    s+=[f'## Flexible workload at {b:g} J per round','','The reference is Feedback, which prices the forecast energy directly in each menu probability. The classifier uses fixed descriptors. [Individual runs](results/price_runs.csv).','']
    s+=values(a,prices)+grid(x,'Feedback',prices[1:],['joint','accuracy','energy','goodput','jain','excess_j'])
    if z:z+='\\midrule\n'
    for j,m in enumerate(prices):
        r=a[a.method==m]
        z+=line([f'{b:g}' if j==0 else '',m,r.joint.sum(),*make_row(r,x,'Feedback',m),f'{r.passes.mean():.2f}',f'{r.energy.mean():.3f}',f'{r.goodput.mean():.3f}'])
wr('price_acc',z)
tx=pd.read_csv(O/'transfer_runs.csv')
xt=pd.read_csv(O/'transfer_tests.csv')
ms=['Feedback','C-FedLAC','NoDual','ScoreOnly','Fixed6']
s+=['## Price transfer to CNN and LTE at 3.75 J','','The reference is Feedback. The three additional pricing variants use the CNN testbed and the same six-request limit. The original C-FedLAC and NoDual rows are rescored under the new target. [Paired tests](results/transfer_tests.csv).','']
s+=values(tx,ms)+grid(xt,'Feedback',ms[1:],['joint','accuracy','energy','goodput','jain','excess_j'])
z=''
for m in ms:
    r=tx[tx.method==m]
    z+=line([m,r.joint.sum(),*make_row(r,xt,'Feedback',m),f'{r.energy.mean():.3f}',f'{r.goodput.mean():.3f}',f'{r.jain.mean():.3f}'])
wr('transfer_table',z)
s+=['## Streaming CIFAR-10 with a common resource optimizer','','[Design and implementation](lit_direct.md) · [Initial twelve seeds](lit_direct_paired.csv) · [Fresh 24 seeds](lit_direct_fresh_paired.csv) · [Resource controls](lit_paired.csv)','','On the fresh seeds ActorOnHu delivered 72.71 updates per run and Hu Algorithm 1 delivered 68.00 (adjusted p = 0.020). Their accuracy and energy contrasts were inconclusive. The adapted selector exceeded the device allowance in 21 of 600 client-seed cases and Hu exceeded it in 10. This comparison uses a different service model.','']
s+=['## Earlier simulator','','[Original study with six scenarios, 11 comparators and three ablations](../Comparisons.md). The workloads differ in features, training, transmission and deadline. Comparing the percentages across testbeds cannot isolate a policy effect.','']
Path('extended/Comparisons.md').write_text('\n'.join(s))
