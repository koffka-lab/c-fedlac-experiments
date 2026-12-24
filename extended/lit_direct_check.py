"""Offline verification of direct comparisons without retraining or loading PyTorch."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parent

def read(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))

def signs(delta):
    # Generate all repeated sums independently by doubling lists. Sort a
    # half and count upper-tail pairs via binary search. Use symmetry.
    def half(values):
        a=np.zeros(1)
        for v in values:
            a=np.r_[a+v,a-v]
        return np.sort(a)
    limit=abs(delta.sum())-1e-10
    if limit<=0:
        return 1.
    left=half(delta[::2])
    right=half(delta[1::2])
    count=np.sum(len(left)-np.searchsorted(left,limit-right,side="left"))
    return 2*count/2**len(delta)


def check(prefix):
    plan=json.loads((ROOT/(prefix+'plan.json')).read_text())
    for path,sha in plan['original_files'].items():
        assert hashlib.sha256((ROOT.parent/path).read_bytes()).hexdigest()==sha,path
    runs=read(prefix+'runs.csv')
    rounds=read(prefix+'rounds.csv')
    if prefix=='lit_direct_':
        runs.extend(row for row in read('lit_runs.csv') if row['policy']=='HuAlgorithm1')
        rounds.extend(row for row in read('lit_rounds.csv') if row['policy']=='HuAlgorithm1')
    seeds=plan['seeds']
    policies=['ActorOnHu','HuAlgorithm1']
    table={(r['policy'],int(r['seed'])):r for r in runs}
    assert len(table)==len(runs)==2*len(seeds)
    assert len(rounds)==40*len(table)
    for policy in policies:
        for seed in seeds:
            run=table[policy,seed]
            trace=[r for r in rounds if r['policy']==policy and int(r['seed'])==seed]
            assert [int(r['step']) for r in trace]==list(range(1,41))
            for row in trace:
                selected,good=int(row['scheduled']),int(row['delivered'])
                assert 0<=good<=selected<2**25 and (good & selected)==good
                assert good.bit_count()==int(row['received']) and selected.bit_count()==3
                assert float(row['p3_gap'])<=1e-8
                if policy=='ActorOnHu':
                    reward=(np.clip(15*float(row['gain']),-1,1)+.08*good.bit_count()
                            -.5*(good!=selected)-.02*float(row['joules']))
                    assert abs(reward-float(row['reward']))<1e-10
            assert sum(int(r['received']) for r in trace)==int(run['delivered'])
            assert abs(sum(float(r['joules']) for r in trace)/40-float(run['joules_per_round']))<1e-10
    contrasts=read(prefix+'paired.csv')
    assert [r['metric'] for r in contrasts]==['accuracy','delivered','joules_per_round']
    raw=[float(r['p']) for r in contrasts]
    for row in contrasts:
        a,h=np.array([[float(table[p,s][row['metric']]) for s in seeds] for p in policies])
        delta=a-h
        assert abs(a.mean()-float(row[policies[0]]))<1e-10
        assert abs(h.mean()-float(row[policies[1]]))<1e-10
        assert abs(delta.mean()-float(row['difference']))<1e-10
        probability=signs(delta)
        assert probability==float(row['p'])
        def adjusted(ps):
            return min(1,max(sum(v>=s for v in ps)*s for s in ps if s<=probability))
        assert adjusted(raw)==float(row['p_holm3'])
        if 'p_holm9' in row:
            assert adjusted(raw+[float(c['p']) for c in read('lit_paired.csv')])==float(row['p_holm9'])
        actor_won=(delta.mean()<0 if row['metric']=='joules_per_round' else delta.mean()>0)
        expected=('ActorOnHu' if actor_won else 'HuAlgorithm1') if adjusted(raw)<=.05 else 'inconclusive'
        assert row['winner_holm3']==expected
    print(prefix, len(seeds),'seeds,',len(rounds),'rounds, three contrasts verified')


if __name__=='__main__':
    for prefix in ['lit_direct_', 'lit_direct_fresh_']:
        check(prefix)
