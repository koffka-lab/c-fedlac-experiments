"""Post hoc mobile service witnesses and lagged-rate diagnostic. No training or policy estimates.

Run python -B -m continuity.witness from the repository root to reproduce
and independently replay the deposited masks. Append --write to regenerate.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from continuity.audit import read, resources, P, H, LIMIT

TOP=9.9999
N=50
CLOCK=np.arange(1,H+1)[:,None]
OUT=Path(__file__).with_suffix('.csv')


def construct(rate,device,p,weight,margin):
    cpu,tx,work,start=device
    room=(3-.34188-p/5)/margin-cpu
    unit=np.divide(8e6*p,rate,out=np.full_like(rate,np.inf),where=rate>0)
    lo=unit/room
    # Scoring proxy assumes equal shares, actual shares are solved after selection.
    cost=.08+work*cpu+tx*unit*.6
    age=np.zeros(N,int)
    codes=[]
    for t in range(H):
        chosen=[]
        if t%6!=5:
            rank=np.lexsort((np.arange(N),lo[t],weight*cost[t]-age))
            used=0.
            for i in rank:
                if used+lo[t,i]<TOP:
                    used+=lo[t,i]
                    chosen.append(i)
                    if len(chosen)==6:
                        break
            if len(chosen)<6:
                chosen=[]
        age+=1
        age[chosen]=0
        codes.append(sum(1<<int(i) for i in chosen))
    return codes


def replay(rate,device,p,codes,forecast,margin):
    """Rebuild shares from deposited masks, then execute against observed rates."""
    cpu,tx,work,start=device
    assert len(codes)==H and all(0<=m<1<<N for m in codes)
    sent=(np.array(codes)[:,None]>>np.arange(N))%2==1
    n=sent.sum(1)
    assert np.isin(n,[0,6]).all() and (n[5::6]==0).all()
    assert np.all(forecast[sent]>0)
    overhead=.34188+.2*p
    slack=(3-overhead)/margin-cpu
    assert (slack>0).all()
    minimum=np.zeros_like(rate)
    minimum[sent]=8*p*1e6/(slack[sent]*forecast[sent])
    spare=TOP-minimum.sum(1)
    share=(minimum+spare[:,None]/6)*sent
    assert (spare>0).all() and (share.sum(1)<=10).all()
    planned=np.zeros_like(rate)
    planned[sent]=8e6*p/(forecast[sent]*share[sent])
    assert (overhead+margin*(cpu+planned))[sent].max()<=3
    # Match the simulator's timeout debit on zero-rate requests.
    air=np.divide(8e6*p,rate*share,out=3-overhead-cpu,where=sent&(rate>0))
    delay=(overhead+cpu+air)*sent
    debit=(.08+work*cpu+tx*air)*sent
    prior=start-np.vstack([np.zeros(N),debit.cumsum(0)[:-1]])
    # No saturation on these data. Reject any witness requiring an unavailable
    # client or a debit above its remaining battery.
    assert (prior[sent]>=.5).all() and (debit<=prior).all()
    got=sent&(delay<=3)&(debit<=prior)&(prior>=.5)&(rate>0)
    age=CLOCK-np.maximum.accumulate(CLOCK*sent,axis=0)
    exposure=np.maximum(age-8,0).sum(1)/400
    eligible=rate*(3-overhead-cpu)>=8e5*p
    low=CLOCK-np.maximum.accumulate(CLOCK*eligible,axis=0)
    # A successful upload requires eligibility. The lower bound uses return
    # ages, whereas the experimental charge uses dispatch ages even on misses.
    assert np.all(low<=CLOCK-np.maximum.accumulate(CLOCK*got,axis=0))
    means=np.array([p*np.mean(n+(n>0)),np.maximum(delay.max(1)/3-1,0).mean(),
                    debit.sum()/H,exposure.mean(),.03*got.sum()/H])
    joint=bool(np.array_equal(got,sent) and got.sum()>=5*H and (means<=LIMIT).all())
    metrics=dict(joint=int(joint),cap=int(joint and means[2]<=3.75),
                strict_age=int(joint and exposure.max()<=.30),returns=int(got.sum()),
                misses=int((sent&~got).sum()),traffic=means[0],excess=means[1],
                energy=means[2],exposure=means[3],credit=means[4],peak_age=exposure.max(),
                max_delay=delay.max(),min_battery=(start-debit.sum(0)).min(),
                G=np.maximum(low-8,0).sum()/(H*400))
    return metrics,dict(failed_rounds=int((sent&~got).any(1).sum()),
                        five=int((means<=LIMIT).all()),floor=int(got.sum()>=5*H),
                        power_limit=int(means[2]<=3.75),slot_limit=int(exposure.max()<=.30))


def rows(mode):
    # Weight fixed for all diagnostics after exploratory full-information checks.
    for dataset in P['datasets']:
        c=dict(c10=10,c100=100,tiny=200)[dataset]
        p=4*(9*(48+512+1024)+160+513*96+97*c)/1e6
        for seed in P['seeds']:
            pred,rate=read(seed)
            device=resources(seed)
            estimate=rate if mode=='current' else pred
            margin=1.15 if mode=='lagged15' else 1.
            codes=construct(estimate,device,p,15,margin)
            metrics,extra=replay(rate,device,p,codes,estimate,margin)
            if mode=='current':
                assert metrics['cap'] and metrics['strict_age']
            else:
                metrics.update(mode=mode,**extra)
            yield dict(dataset=dataset,seed=seed,mb=p,**metrics,
                       masks=' '.join(map(str,codes)))


def check_csv(path,data,write):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    for r in data:
        writer.writerow({k:format(v,'.10f') if isinstance(v,float) else v for k,v in r.items()})
    if write:
        path.write_text(buf.getvalue())
    assert path.read_text()==buf.getvalue(),path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    shown={m:list(rows(m)) for m in ('current','lagged','lagged15')}
    check_csv(OUT,shown['current'],args.write)
    check_csv(OUT.with_name('witness_lagged.csv'),shown['lagged']+shown['lagged15'],args.write)
    for mode,data in shown.items():
        for dataset in [*P['datasets'],'all']:
            runs=[r for r in data if dataset=='all' or r['dataset']==dataset]
            fields=['joint','cap','strict_age','returns','misses']
            if mode!='current':
                fields+=['failed_rounds','five','floor','power_limit','slot_limit']
            print(mode,dataset,{k:sum(r[k] for r in runs) for k in fields})
            if dataset=='all':
                for k in ('returns','energy','exposure','peak_age','max_delay','min_battery','G'):
                    a=[r[k] for r in runs]
                    print(k,min(a),max(a))


if __name__=='__main__':
    main()
