"""Check released tables, recompute exact inference and compare archived job outputs."""
from pathlib import Path
import argparse
import zipfile
import numpy as np
import pandas as pd
import json
O=Path(__file__).resolve().parent/'results'
def check_table(a,b):
    cols=['experiment','family','dataset','metric']
    total=0
    for (group,family,ds,k),block in b.groupby(cols):
        sample=a[a.dataset==ds]
        if family=='pressure':
            sample=sample[sample.allowance==float(group[6:])]
        x=sample.pivot(index='seed',columns='method',values=k)
        assert x.shape[0]==12
        ref=block.reference.iloc[0]
        d=x[[ref]].to_numpy()-x[block.baseline].to_numpy()
        if k in ['joint','miss','idle','backup','accuracy']: d*=100
        delta=d.mean(0)
        sign=2*((np.arange(4096)[:,None]>>np.arange(12))&1)-1
        p=(np.abs(sign@d/12)+1.e-9>=np.abs(delta)).mean(0)
        adj=np.array([min(1.,max(t*sum(p>=t) for t in set(p) if t<=v)) for v in p])
        for raw,reported in [(p,block.p),(adj,block.p_holm),(delta,block.difference)]:
            np.testing.assert_allclose(raw,reported.to_numpy(),atol=1e-7,rtol=0)
        for i,row in enumerate(block.itertuples()):
            if adj[i]>.05:
                answer='identical' if (np.abs(d[:,i])<1e-10).all() else 'inconclusive'
            elif (delta[i]<0 if k in ['energy','miss','excess_j','idle','backup'] else delta[i]>0):
                answer=ref
            else:answer=row.baseline
            assert answer==row.winner,(row,answer)
            total+=1
    return total
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=Path,help='Parent directory of newly regenerated *_jobs folders')
    p.add_argument('--extract',type=Path,help='Unpack stored checkpoints into a fresh empty directory')
    args=p.parse_args()
    n=0
    tests=pd.read_csv(O/'contrasts.csv')
    for s in ['cnn','price','repair','transfer']:
        table=pd.read_csv(O/(s+'_runs.csv'))
        b=(tests[tests.experiment=='LTE'] if s=='cnn' else tests[tests.family=='pressure'] if s=='price'
           else pd.read_csv(O/(s+'_tests.csv')))
        n+=check_table(table,b)
    assert n==888
    print(n,'non-streaming contrasts checked from the per-run records')
    if args.extract and args.extract.exists() and list(args.extract.iterdir()): raise FileExistsError(args.extract)
    paths=set()
    for f in sorted(O.glob('*.zip')):
        folder=f.name.split('_')[0]+'_jobs'
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None
            for fname in z.namelist():
                assert Path(fname).name==fname and Path(fname).suffix in {'.npz','.json'}
                sub=Path(folder)/fname
                assert sub not in paths
                paths.add(sub)
                if args.jobs:assert z.read(fname)==(args.jobs/sub).read_bytes(),sub
                if args.extract:
                    out=args.extract/sub
                    out.parent.mkdir(exist_ok=True,parents=True)
                    out.write_bytes(z.read(fname))
    assert len(paths)==384
    if args.jobs:assert (args.jobs/'tuned_jobs/choices.json').read_bytes()==(O/'choices.json').read_bytes()
    if args.extract:(args.extract/'tuned_jobs/choices.json').write_bytes((O/'choices.json').read_bytes())
    print(len(paths),'job summaries and trace files', 'matched regenerated data' if args.jobs else 'passed integrity checks')
if __name__=='__main__':main()
