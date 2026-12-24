"""One-slot feasibility diagnostic for 10-client pools. Independent of learning."""
import itertools,csv
from pathlib import Path
import numpy as np
from experiment import P,CTRL,CFG
def frontier():
    rows=[]
    for seed in CFG['seeds']:
        g=np.random.default_rng(90000+seed)
        n=40
        s=8*P/g.uniform(2.4,8.5,(n,10))
        cpu=g.uniform(.45,1.6,(n,10))
        p=g.uniform(.08,.24,(n,10))
        u=g.uniform(.35,.85,(n,10))
        battery=g.uniform(1.1,5,(n,10))
        for d in [6,7,8,10,12]:
            for emax in [9,15]:
                exact=np.zeros(n,int); equal=exact.copy()
                for k in (5,6,7):
                    ids=np.array(list(itertools.combinations(range(10),k)))
                    r=s[:,ids]; c=cpu[:,ids]; a=p[:,ids]; f=u[:,ids]
                    b=battery[:,ids]
                    # Constraints under service envelope 1.15 and one local pass.
                    fixed=.08+1.15*f*c
                    q=1.15*a*r
                    air=r.sum(2,keepdims=True)/10
                    energy=fixed+1.15*a*air
                    feasible=((CTRL+1.15*(c+air)<=d)&(energy<=b)).all(2)&(energy.sum(2)<=emax)
                    equal[feasible.any(1)]=k
                    slack=d-CTRL-1.15*c
                    lower=np.maximum(1.15*r/slack,q/np.maximum(1e-15,b-fixed))
                    ok=((slack>0)&(b>fixed)).all(2)&(lower.sum(2)<=10)
                    # With positive q and lower bounds, freeze violated entries.
                    qq=q[ok]; ll=lower[ok]; scale=np.sqrt(qq)
                    locked=np.zeros(ll.shape,bool)
                    for iteration in range(k+1):
                        rem=10-(ll*locked).sum(1,keepdims=True)
                        denom=(scale*~locked).sum(1,keepdims=True)
                        alloc=np.where(locked,ll,rem*scale/np.maximum(denom,1e-30))
                        bad=(alloc<ll)&~locked
                        if not bad.any(): break
                        locked |= bad
                    assert (alloc+1e-10>=ll).all() and np.allclose(alloc.sum(1),10)
                    ok[ok]=((fixed[ok]+qq/alloc).sum(1)<=emax)
                    assert not np.any(feasible & ~ok)
                    exact[ok.any(1)]=k
                for j in range(n):
                    rows.append((seed,j,d,emax,equal[j],exact[j]))
    return rows
if __name__=='__main__':
    rows=frontier()
    with open(Path('results')/'frontier.csv','w',newline='') as file:
        w=csv.writer(file);w.writerow(['seed','pool','deadline','cap','equal','optimal']);w.writerows(rows)
    for d in [6,7,8,10,12]:
        for b in [9,15]:
            a=np.array([row[-2:] for row in rows if row[2:4]==(d,b)])
            print(d,b,len(a),*(a>0).sum(0),int((a[:,1]>a[:,0]).sum()))
