"""Independently audit network execution from the recorded actions, without training.

From comnet: python audit.py [../work] or python audit.py --published
The second form reads the archived traces and runs.csv, without a data download.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

FIELDS = ('round selected epochs goodput miss traffic excess energy exposure credit jain '
          'val_loss val_acc margin theta_norm dual_l1 selected_bits success_bits').split()
BUDGETS = FIELDS[5:10]
N = 50
PACKET = 4.351528
EPS = 1e-10


def check(condition, what):
    if not np.all(condition):
        raise ValueError(f'{case}: {what}')


def close(left, right, what, tol=EPS):
    diff = np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float))
    check(np.isfinite(diff) & (diff <= tol), f'{what}, maximum error {diff.max()}')


def decode(bits):
    check((bits >= 0) & (bits < (1 << N)) & (bits == np.floor(bits)), 'invalid bitset')
    return ((bits.astype(np.int64)[..., None] >> np.arange(N)) & 1).astype(bool)


def radio(seed, scenario, rounds):
    # Reconstruct only the independent radio random stream and shock process.
    g = np.random.default_rng(30000 + seed)
    width = (rounds, N)
    rates = g.uniform(3.6, 7.4, N)
    process = g.normal(size=width)
    innovation = (1 - .85**2)**.5
    for r in range(1, rounds):
        process[r] = .85*process[r-1] + innovation*process[r]
    throughput = np.clip(rates * np.exp(.16*process), 2.4, 8.5)
    cpu = g.uniform(.45, 1.6, N) * g.uniform(.92, 1.08, width)
    radio_watts, cpu_watts = g.uniform(.08, .24, N), g.uniform(.35, .85, N)
    initial = g.uniform(90, 145, N)
    error = g.uniform(.87, 1.15, width)
    shock_factor = g.uniform(1.25, 2.4, width)
    affected = g.choice(N, 20, replace=False)
    if scenario == 'exact':
        error[:] = 1
    if scenario == 'shock':
        error[30:70, affected] = shock_factor[30:70, affected]
    return throughput, cpu, radio_watts, cpu_watts, initial, error, affected


def verify(rows, arr, dataset, scenario, seed, cfg, seen, totals):
    methods, h = cfg['methods'], cfg['rounds']
    check(len(rows) == len(methods), 'row count')
    check(arr.shape == (len(methods), h, len(FIELDS)), 'trace shape')
    check(np.isfinite(arr), 'nonfinite trace')
    c = {k: arr[..., j] for j, k in enumerate(FIELDS)}
    selected, logged_success = map(decode, (c['selected_bits'], c['success_bits']))
    check(~logged_success | selected, 'undispatched success')
    m = selected.sum(-1)
    epochs = c['epochs']
    close(c['round'], np.arange(1, h+1), 'round index')
    close(c['selected'], m, 'dispatch multiplicity')
    check(m <= 10, 'admission cap')
    check((epochs == 1) | (epochs == 2), 'epoch count')
    if scenario == 'matched':
        check(((m == 6) | (m == 0)) & (epochs == 1), 'matched profile')
    if scenario == 'shock':
        check((c['margin'] >= 1.15) & (c['margin'] <= 2.4), 'shock margin')
        close(c['margin'][:, :31], 1.15, 'pre-shock margin')
    else:
        close(c['margin'], 1. if scenario == 'exact' else 1.15, 'margin')
    check((c['val_acc'] >= 0) & (c['val_acc'] <= 1) & (c['val_loss'] >= 0), 'control scores')
    close(1000*c['val_acc'], np.rint(1000*c['val_acc']), 'control set size')
    check((c['theta_norm'] >= 0) & (c['dual_l1'] >= 0) & (c['dual_l1'] <= 5), 'actor diagnostics')

    # Time in seconds and energy in joules. Evaluate every candidate client
    # simultaneously from its bit and the seed's exogenous field.
    rate, cpu, tx, power, initial, factors, cohort = radio(seed, scenario, h)
    deadline = 8 if scenario == 'tight' else 12
    limits = np.array([5*PACKET if scenario == 'overload' else 37.5, .04, 15., .30, .25])
    air = (selected * (PACKET*8/rate)).sum(-1, keepdims=True)/10
    compute = cpu * epochs[..., None]
    fixed = .34188 + 8*PACKET/40
    durations = selected * (fixed + (air + compute)*factors)
    demand = selected * (.08 + (air*tx + compute*power)*factors)
    # Split the cumulative energy ledger at the one capacity shock. No ordered
    # client iteration, action selection, optimizer or simulator code is reused.
    prior = np.cumsum(demand, axis=1) - demand
    battery = np.maximum(0., initial - prior)
    if scenario == 'shock':
        battery[:, 30:, cohort] = np.maximum(
            0., .25*battery[:, 30:31, cohort] - (prior[:, 30:, cohort]-prior[:, 30:31, cohort]))
    check(~selected | (battery >= .5-EPS), 'unavailable dispatch')
    actual = selected & (durations <= deadline) & (demand <= battery)
    check(actual == logged_success, 'independently replayed success')
    spent = np.minimum(battery, demand)
    completed = actual.sum(-1)
    missed = m != completed
    close(c['goodput'], completed, 'success count')
    close(c['miss'], missed, 'failed dispatch')
    t = np.arange(1, h+1)[None, :, None]
    age = t - np.maximum.accumulate(t*selected, axis=1)
    service = np.cumsum(actual, axis=1)
    balance = np.square(service.sum(-1)) / np.maximum(1, N*np.square(service).sum(-1))
    close(c['jain'], balance, 'Jain index')
    costs = np.stack([PACKET * (m + (m > 0)),
                      np.maximum(0., durations.max(-1) - deadline)/deadline,
                      spent.sum(-1), np.maximum(0, age-8).sum(-1)/(8*N), .03*completed], axis=-1)
    for j, name in enumerate(BUDGETS):
        close(c[name], costs[..., j], name)
    close(c['credit'].sum(axis=1), .03*service[:, -1].sum(-1), 'credit ledger')
    means = costs.mean(1)
    budget_ok = (means <= limits + EPS).all(-1)
    served = completed.sum(-1) >= 5*h
    hard = ~missed.any(-1)
    joint = budget_ok & served & hard
    metrics = dict(zip(BUDGETS, means.T))
    metrics.update(jain=balance[:, -1], miss=missed.mean(-1), goodput=completed.mean(-1),
                   empty=(m == 0).mean(-1), five=budget_ok, service=served, hard=hard, joint=joint)
    for j, (method, row) in enumerate(zip(methods, rows)):
        key = (row['dataset'], row['scenario'], int(row['seed']), row['method'])
        check(key == (dataset, scenario, seed, method) and key not in seen, 'key mismatch or duplicate')
        seen.add(key)
        for name, expected in metrics.items():
            close(float(row[name]), expected[j], method+' '+name)
        acc, loss = float(row['accuracy']), float(row['testloss'])
        check(0 <= acc <= 1 and np.isfinite(loss) and loss >= 0, 'held-out ranges')
        close(10000*acc, round(10000*acc), 'held-out denominator')
        check(re.fullmatch('[a-f0-9]{64}', row['fingerprint']) is not None, 'model hash syntax')
    totals.update(dict(trajectories=len(rows), rounds=m.size, dispatches=int(m.sum()),
                       successful_updates=int(completed.sum()), missed_rounds=int(missed.sum()),
                       idle_rounds=int((m == 0).sum()), five=int(budget_ok.sum()),
                       service=int(served.sum()), hard=int(hard.sum()), joint=int(joint.sum())))
    for j, name in enumerate(BUDGETS):
        totals['violations_'+name] += int((means[:,j] > limits[j] + EPS).sum())


def negative_controls(rows, arr, ds, sc, seed, cfg):
    """Inject one error at a time in memory. Preserve all source records."""
    mutations = BUDGETS + ['jain', 'success_bits', 'joint', 'duplicate_key']
    for name in mutations:
        changed = [dict(row) for row in rows]
        t = arr.copy()
        if name == 'duplicate_key':
            changed[1] = changed[0]
        elif name == 'joint':
            changed[0]['joint'] = 1 - int(changed[0]['joint'])
        elif name == 'success_bits':
            i, j = np.argwhere(t[..., 17] > 0)[0]
            t[i, j, 17] = 0
        else:
            t[0, 0, FIELDS.index(name)] += 1e-5
        try:
            verify(changed, t, ds, sc, seed, cfg, set(), Counter())
        except ValueError:
            continue
        raise RuntimeError(f'undetected mutation in {name}')
    return mutations


def audit(root, published, output):
    global case
    case = 'protocol'
    protocol = Path('protocol.json').read_bytes()
    cfg = json.loads(protocol)
    axes = [cfg[k] for k in ('datasets', 'scenarios', 'seeds', 'methods')]
    for axis in axes:
        check(len(axis) > 0 and len(set(axis)) == len(axis), 'empty or duplicate protocol level')
    expected = set(product(*axes))
    counts, seen = Counter(), set()
    if published:
        with Path('results/runs.csv').open(newline='') as f:
            records = list(csv.DictReader(f))
        check(len(records) == len(expected), 'archived run count')
        first = 0
    else:
        batch_names = {f'{d}_{s}_{i}' for d, s, i in product(*axes[:3])}
        for suffix in ['.json', '.npz']:
            check({p.stem for p in root.glob('*'+suffix)} == batch_names, 'missing or extra '+suffix)
    for ds, sc in product(*axes[:2]):
        case = f'{ds}_{sc}'
        if published:
            with np.load(f'results/traces/{case}.npz', allow_pickle=False) as f:
                check(f['columns'].tolist() == FIELDS, 'column order')
                check(f['seeds'].tolist() == cfg['seeds'], 'seed order')
                check(f['methods'].tolist() == cfg['methods'], 'method order')
                trace = f['values']
                check(len(trace) == len(cfg['seeds']), 'archived trace count')
        for i, seed in enumerate(cfg['seeds']):
            case = f'{ds}_{sc}_{seed}'
            if published:
                rows = records[first:first + len(axes[-1])]
                first += len(rows)
                arr = trace[i]
            else:
                rows = json.loads((root/(case+'.json')).read_bytes())
                with np.load(root/(case+'.npz'), allow_pickle=False) as f:
                    arr = f['trace']
            verify(rows, arr, ds, sc, seed, cfg, seen, counts)
            if (ds, sc, seed) == tuple(level[0] for level in axes[:3]):
                controls = negative_controls(rows, arr, ds, sc, seed, cfg)
    check(seen == expected, 'incomplete factorial')
    report = {'status': 'PASS', 'protocol_sha256': hashlib.sha256(protocol).hexdigest(),
              'detected_mutations': controls, 'absolute_tolerance': EPS, 'counts': dict(counts), 'rounds_per_trajectory': cfg['rounds'],
              'scope': 'Network and accounting replay conditional on recorded dispatches and epochs. '
                       'No re-training, action ranking, adaptive margin reconstruction or test score validation.'}
    encoded = json.dumps(report, indent=2, sort_keys=True)+'\n'
    if output is not None:
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(encoded)
    print(encoded, end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=Path('../work'))
    parser.add_argument('--published', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('results/audit.json'))
    args = parser.parse_args()
    audit(args.root, args.published, args.out)
