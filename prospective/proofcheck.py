"""Small exact enumeration of the sorted-vector dominance in the exchange rule."""
from itertools import combinations,product
import numpy as np
from prospective.design import viable

def check():
    n,k=6,3
    actions=np.array([np.isin(np.arange(n),a) for a in combinations(range(n),k)])
    # Relabel so S={0,1,2}. All within-set and outside age orders are present.
    ids=np.arange(n)
    ages=np.array(list(product(range(5),repeat=n)))
    age_after=(ages[:,None,:]+1)*(~actions[None,:,:])
    ordered=np.sort(age_after,axis=2)
    count=0
    # All three current choices are available. Any subset outside can be unavailable.
    for flags in product([0,1],repeat=n-k):
        outside=ids[k:][np.array(flags,bool)]
        mask=np.concatenate([np.ones(k,bool),np.array(flags,bool)])
        allowed=(~actions|mask).all(1)
        fewest=actions[:,k:].sum(1)
        remove=np.argsort(ages[:,:k],kind='stable')
        insert=outside[np.argsort(-ages[:,outside],kind='stable')]
        b=age_after[:,0,:].copy()
        use=np.arange(len(b))
        for budget in range(len(outside)+1):
            if budget:
                i=remove[:,budget-1]; j=insert[:,budget-1]
                take=ages[use,j]>ages[use,i]
                b[use[take],i[take]]=ages[use[take],i[take]]+1
                b[use[take],j[take]]=0
            ok=allowed&(fewest<=budget)
            trial=np.sort(b,axis=1)
            assert np.all(trial[:,None,:]<=ordered[:,ok,:])
            count+=len(ages)*int(ok.sum())
    rng=np.random.default_rng(9081)
    for j in range(5000):
        a=rng.integers(0,2+j%25,size=50)
        steps=int(rng.integers(0,101))
        b=a.copy()
        feasible=True
        for _ in range(steps):
            b+=1
            b[np.argsort(b)[-6:]]=0
            if np.maximum(b-8,0).sum()>120:
                feasible=False
                break
        assert viable(a,steps)==feasible
    print(len(ages),'age vectors,',count,'vector comparisons and 5000 continuation checks passed.')

if __name__=='__main__':check()
