"""Exploratory test of price feedback under fixed-effort CNN and LTE trace replay."""
from extended import replay as cnn
from extended.pressure import Pricing
from extended.radio_audit import verify
from pathlib import Path
import numpy as np
import json,time,argparse
from concurrent.futures import ProcessPoolExecutor
BUDGET=3.75
ARMS=['Feedback','Fixed6','ScoreOnly']
def task(args):
    ds,seed,out=args
    cnn.ex.Actor=Pricing
    cnn.ex.LAC=tuple(ARMS)
    Pricing.target=BUDGET
    w=cnn.ex.sample_world(ds,seed)
    w['radio']=cnn.rates(seed)
    w['rgb']=np.load('../data/'+ds+'_rgb.npy',mmap_mode='r')
    w['tx']=cnn.as_tensor(w['rgb'][-10000:].copy())
    w['ty']=cnn.torch.tensor(w['yt'])
    rows=[];traces=[];logs=[]
    for name in ARMS:
        row,tr=cnn.simulate(w,name)
        verify(row,tr)
        log=np.array(Pricing.monitor.log)
        np.testing.assert_allclose(log[:,1],tr[:,6],rtol=0,atol=1e-10)
        if name!='Fixed6':
            next_price=np.clip(log[:,0]+2*(tr[:,6]/BUDGET-.95),0,12)
            np.testing.assert_allclose(next_price[:-1],log[1:,0],rtol=0,atol=1e-10)
        else: assert (log[:,0]==6.).all()
        row.update(price=log[:,0].mean())
        rows.append(row);traces.append(tr);logs.append(log)
    k=ds+'_'+str(seed)
    (out/(k+'.json')).write_text(json.dumps(rows,indent=1))
    np.savez_compressed(out/(k+'.npz'),trace=traces,names=ARMS,fields=cnn.FIELDS,
                        prices=logs,price_fields=['price','joules','change','predicted_ratio_drop'])
    return k
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('../transfer_jobs'))
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    jobs=[(ds,s,args.out) for ds in cnn.ex.CFG['datasets'] for s in cnn.SEEDS]
    start=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,k in enumerate(pool.map(task,jobs)):
            print(i+1,len(jobs),k,round(time.monotonic()-start,2),flush=True)
