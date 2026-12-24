"""Run python score/returns.py from the manuscript root to verify both tables.
Add --write to regenerate them. Requires NumPy and archived records only.
"""
import argparse
import csv
from io import StringIO
from itertools import product
import json
from pathlib import Path
import numpy as np


def records(name):
    with open(name, newline='') as file:
        return list(csv.DictReader(file))


def scores():
    plan = json.loads(Path('protocol.json').read_text())
    passes = {(r['dataset'], int(r['seed']), r['method']): int(r['joint'])
              for r in records('results/runs.csv') if r['scenario']=='nominal'}
    signs = np.array(list(product((-1., 1.), repeat=12)))
    for ds, classes in [('c10', 10), ('c100', 100), ('tiny', 200)]:
        with np.load(f'results/traces/{ds}_nominal.npz') as z:
            names, seeds = z['methods'].tolist(), z['seeds'].tolist()
            assert names==plan['methods'] and seeds==plan['seeds']
            v = dict(zip(z['columns'], np.moveaxis(z['values'], -1, 0)))
        # The initial classifier has zero logits. Clip each loss change separately.
        delta = -np.diff(v['val_loss'], axis=-1, prepend=np.log(classes))
        gains = np.clip(15*delta, -1, 1).sum(-1)
        service = .08*v['goodput'].sum(-1)
        penalty = .50*v['miss'].sum(-1) + .02*v['energy'].sum(-1)
        g = gains+service-penalty
        assert g.shape==(12,15) and np.isfinite(g).all()
        diff = g[:,[0]] - g[:,1:12]
        assert names[1:12]==plan['baselines']
        raw = (np.abs(signs@diff)>=np.abs(diff.sum(0))-1e-10).mean(0)
        for i, method in enumerate(names):
            p = adj = ''
            if 1<=i<=11:
                p = raw[i-1]
                adj = min(1., max(q*(raw>=q).sum() for q in raw if q<=p))
            yield dict(dataset=ds, method=method, n=len(seeds),
                       joint_passes=sum(passes[ds,s,method] for s in seeds),
                       mean_clipped_gain=gains[:,i].mean(), mean_service=service[:,i].mean(),
                       mean_penalty=penalty[:,i].mean(), mean_score=g[:,i].mean(),
                       sd_score=g[:,i].std(ddof=1), p_vs_actor=p, p_holm11=adj)


def fallback(seed, bits):
    # Recreate only the exogenous clocks and large-scale forecasts. Values of
    # the shuffled class indices do not affect the random generator state.
    rng = np.random.default_rng(seed)
    for _ in range(10): rng.permutation(np.arange(5000))
    for _ in range(5): rng.permutation(10)
    for t in range(1,41): rng.integers(0,t*50,(25,32))
    path_gain = (1000*np.sqrt(rng.random(25)))**(-4)
    power = 10**((rng.uniform(10,30,25)-30)/10)
    fmax = rng.uniform(.02,1.5,(40,25))*1e9
    upload = bits*3/(.65*1e7*np.log2(1+3*power*path_gain/1e-10))
    return int((((10-upload)>=1e8/fmax).sum(1)<3).sum())


def concentration():
    steps = records('extended/lit_direct_fresh_rounds.csv')
    runs = records('extended/lit_direct_fresh_runs.csv')
    bits, = {int(r['bits']) for r in steps}
    counts = {s:fallback(s,bits) for s in range(18301,18325)}
    assert {s:n for s,n in counts.items() if n}=={18306:40,18310:1,18319:40}
    for policy in ['ActorOnHu','HuAlgorithm1']:
        energy, total, excess, missed = 0.,0.,0,0
        rows = [r for r in runs if r['policy']==policy]
        assert sorted(int(r['seed']) for r in rows)==list(counts)
        for r in rows:
            unit = [x for x in steps if x['policy']==policy and x['seed']==r['seed']]
            assert sorted(int(x['step']) for x in unit)==list(range(1,41))
            actual = sum(float(x['joules']) for x in unit)
            assert abs(actual/40-float(r['joules_per_round']))<1e-10
            total += actual
            missed += int(r['excess_clients'])
            if counts[int(r['seed'])]==40:
                energy += actual
                excess += int(r['excess_clients'])
        yield dict(policy=policy, all_round_fallback_seeds='18306 18319',
                   all_40_seed_joules=energy, total_joules=total, share_pct=100*energy/total,
                   all_40_seed_overruns=excess, all_overruns=missed)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    for name, table in [('reward.csv',list(scores())),('concentration.csv',list(concentration()))]:
        f=StringIO()
        writer=csv.DictWriter(f, fieldnames=table[0].keys(), lineterminator='\n')
        writer.writeheader()
        for row in table:
            writer.writerow({k:format(x,'.12g') if isinstance(x,float) else x for k,x in row.items()})
        path=Path(__file__).resolve().parent/name
        data=f.getvalue().encode()
        if args.write: path.write_bytes(data)
        elif path.read_bytes()!=data: raise ValueError('Difference in '+name)
        print(name,len(table),'rows')
