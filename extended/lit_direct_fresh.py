"""Independent 24-seed frozen repeat of the direct selector comparison."""
import argparse
import hashlib
import json
import itertools
from . import lit_direct as direct
from .lit_direct import ROOT, hu, replay, ActorOnHu, holm, torch, np


def probability(delta):
    """Exact two-sided sign assignment count using two disjoint signed half sums."""
    assert len(delta)==24
    signs = np.array(list(itertools.product((-1.,1.),repeat=12)))
    lo,hi = signs@delta[:12],signs@delta[12:]
    threshold = abs(delta.sum()) - 1.e-10
    n = sum(np.count_nonzero(np.abs(block[:,None] + hi) >= threshold)
            for block in np.split(lo,64))
    return n / 2**24


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    plan = json.loads((ROOT/'lit_direct_fresh_plan.json').read_text())
    old = json.loads((ROOT/'lit_direct_plan.json').read_text())
    assert not (set(plan['seeds']) & set(old['seeds']))
    assert len(set(plan['seeds']))==len(plan['seeds'])==24
    for group in (old,plan):
        for name, sha in group['original_files'].items():
            assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==sha, name
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(hu.DATA/'c10.npz') as f:
        train=f['y']
        y=torch.from_numpy(np.r_[train,f['z']]).long()
    x=torch.from_numpy(np.load(hu.DATA/'c10_rgb.npy')).permute(0,3,1,2).float()/64.-2.
    assert len(x)==len(y)==60000
    runs,rounds=[],[]
    for seed in plan['seeds']:
        env=hu.world(seed,train)
        for ctrl in (ActorOnHu(seed),None):
            steps,result=replay(seed,env,x,y,ctrl)
            runs.append(result)
            rounds.extend(steps)
        print(seed,'complete',flush=True)
    pairs=[]
    for metric in old['metrics']:
        a,h=np.array([r[metric] for r in runs]).reshape(-1,2).T
        delta=a-h
        boot=np.random.default_rng(2910).choice(delta,(20000,len(delta))).mean(1)
        l,u=np.quantile(boot,[.025,.975])
        pairs.append(dict(metric=metric,ActorOnHu=a.mean(),HuAlgorithm1=h.mean(),
                          difference=delta.mean(),low=l,high=u,p=probability(delta)))
    for row,adj in zip(pairs,holm([r['p'] for r in pairs])):
        row['p_holm3']=adj
        favorable=row['difference']*(-1 if row['metric']=='joules_per_round' else 1)>0
        row['winner_holm3']=('ActorOnHu' if favorable else 'HuAlgorithm1') if adj<=.05 else 'inconclusive'
    for name,records in [('runs',runs),('rounds',rounds),('paired',pairs)]:
        hu.write(records,ROOT/('lit_direct_fresh_'+name+'.csv'),args.verify)
    for row in pairs:
        print(row)

if __name__=='__main__':
    main()
