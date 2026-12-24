"""Audit causal LTE execution from proposal and dispatch masks, without training code."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np
if __package__:
    from .radio import rates, LTE_SHA256
else:
    from radio import rates, LTE_SHA256

F = 'time requested goodput miss traffic excess energy exposure credit jain val_loss val_acc backup max_delay selected_bits success_bits proposed_bits dual_l1'.split()
METHODS = set('C-FedLAC PPO-L FedPPOSource HuStream ELCS Hermes FedCSGreedy OortSource Random Rotation MaxAge UniformMenu NoDual FedPPO Hu FedCS Oort'.split())
C = {'c10': 10, 'c100': 100, 'tiny': 200}
H, N, K = 100, 50, 6
CAP = np.array([37.5, .04, 15., .30, .25])
TIME = np.arange(1, H + 1)
EPS = 1.e-10


def require(ok, description):
    if not ok:
        raise ValueError(description)


def check(actual, expected, field):
    if not np.allclose(actual, expected, rtol=0, atol=EPS):
        raise ValueError(f"{field}: maximum error {np.max(np.abs(actual - expected))}")


def bits(values):
    require(np.all((values >= 0) & (values < 2**N) & (np.floor(values) == values)),
            'incorrect integer mask')
    return ((values.astype('int64')[:, None] >> np.arange(N)) & 1).astype(bool)


@lru_cache(maxsize=16)
def resources(seed):
    # Keep the radio source and the host power seed streams separate. Skip the
    # two synthetic rate draws in the latter to reconstruct its exact position.
    rng = np.random.default_rng(seed + 30000)
    rng.random(N)
    rng.standard_normal((H, N))
    cpu = rng.uniform(.45, 1.6, N) * rng.uniform(.92, 1.08, (H, N))
    tx = rng.uniform(.08, .24, N)
    work = rng.uniform(.35, .85, N)
    energy = rng.uniform(90., 145., N)
    realized = rates(seed)
    predicted = np.vstack((np.full((1, N), 4e6), realized[:-1]))
    return cpu, tx, work, energy, predicted, realized


def verify(row, trace):
    require(np.isfinite(trace).all() and trace.shape == (H, len(F)), 'trace shape or NaNs')
    z = dict(zip(F, trace.T))
    proposed, selected, success = (bits(z[name + '_bits']) for name in
                                    ('proposed', 'selected', 'success'))
    require(np.all(proposed.sum(axis=1) <= K), 'proposal cardinality')
    # Three bias-free convolutions with GroupNorm, two biased dense layers.
    n = (9 * (3*16 + 16*32 + 32*32) + 2*(16+32+32) +
         (512+1)*96 + (96+1)*C[row['dataset']])
    payload = 4*n / 1e6
    fixed = .34188 + payload / 5.
    check(row['mb'], payload, 'model bytes')
    cpu, tx, work, initial, predicted, real = resources(row['seed'])

    # Equal predicted completion gives the realized air time in a single product
    # of total predicted air time and the forecast-to-measurement ratio.
    unit_time = (8e6 * payload / 10) / predicted
    air = ((unit_time * selected).sum(1)[:, None] * predicted / real) * selected
    duration = (cpu + fixed) * selected + air
    demand = (.08 + cpu * work) * selected + tx * air
    prior = np.vstack([np.zeros(N), np.cumsum(demand, axis=0)[:-1]])
    available = np.maximum(0., initial - prior)
    delivered = selected & (duration <= 3.) & (demand <= available)
    require(np.array_equal(delivered, success), 'delivery bits')

    # The request age at the end of round t is t minus the last request time.
    last = np.maximum.accumulate(TIME[:, None] * selected, axis=0)
    age_end = TIME[:, None] - last
    age_if_idle = np.vstack([np.zeros(N, int), age_end[:-1]]) + 1
    eligible = available >= .5

    def legal(mask):
        forecast = (unit_time * mask).sum(1)[:, None]
        cap_energy = (.08 + 1.15 * (cpu * work + tx * forecast)) * mask
        current = ((mask.sum(1) == K) & (cap_energy.sum(1) <= 15.)
                   & ((~mask | eligible).all(1)) & (cap_energy <= available).all(1))
        deadline = ((fixed + 1.15 * (cpu + forecast)) * mask).max(1) <= 3.
        debt = (np.maximum(0, age_if_idle-8) * ~mask).sum(1)
        return current & deadline & (debt <= .30*8*N + EPS)

    backup = ~legal(proposed)
    # The stable sort breaks age ties in ascending client index.
    order = np.argsort(np.where(eligible, -age_if_idle, 1), axis=1, kind='stable')
    oldest = np.zeros_like(selected)
    np.put_along_axis(oldest, order[:, :K], True, axis=1)
    fallback = oldest & legal(oldest)[:, None]
    require(np.array_equal(np.where(backup[:, None], fallback, proposed), selected),
            'fallback sequence or selected bits')

    sent = selected.sum(1)
    done = delivered.sum(1)
    failures = (sent > done).astype(int)
    counts = np.cumsum(delivered, axis=0)
    jain = counts.sum(1)**2 / np.maximum(1, N * (counts**2).sum(1))
    peak = duration.max(1)
    costs = np.column_stack([
        (sent + (sent > 0)) * payload, np.maximum(peak - 3., 0.) / 3.,
        np.minimum(demand, available).sum(1), np.maximum(age_end-8, 0).sum(1)/(8*N),
        done * .03])
    dual = np.zeros((H+1, 5))
    if row['method'] in {'C-FedLAC', 'PPO-L', 'UniformMenu'}:
        for t, step in enumerate(.025 * (costs / CAP - .8)):
            dual[t+1] = np.clip(dual[t] + step, 0., 1.)
    fields = dict(zip(F[4:9], costs.T))
    fields.update(time=TIME, requested=sent, goodput=done, miss=failures,
                  jain=jain, backup=backup.astype(int), max_delay=peak,
                  dual_l1=dual[1:].sum(1))
    for key, expected in fields.items():
        check(z[key], expected, key)
    averages = costs.mean(0)
    five = int(np.all(averages <= CAP + EPS))
    joint = int(five and done.sum() >= 500 and failures.sum() == 0)
    summary = dict(zip(F[4:9], averages))
    summary.update(goodput=done.mean(), miss=failures.mean(), backup=backup.mean(),
                   idle=(sent == 0).mean(), jain=jain[-1], five=five, joint=joint)
    for key, value in summary.items():
        check(row[key], value, 'summary ' + key)

    # Check metadata/ranges, not the correctness of CNN optimization.
    require(np.all((0 <= z['val_acc']) & (z['val_acc'] <= 1) & (z['val_loss'] >= 0))
            and 0 <= row['accuracy'] <= 1 and 0 <= row['testloss'] < np.inf, 'score range')
    require(row['restart'] >= 0 and (row['method']=='OortSource' or row['restart']==0),
            'unexpected restart')
    require(re.fullmatch('[0-9a-f]{64}', row['model']), 'model hash format')
    require(hashlib.sha256(trace.tobytes()).hexdigest() == row['trace'], 'trace hash')
    return Counter(trajectories=1, rounds=H, attempts=int(sent.sum()), returns=int(done.sum()),
                   failed_rounds=int(failures.sum()), fallbacks=int(backup.sum()),
                   idle=int((sent==0).sum()), five=five, joint=joint)


def mutations(row, trace):
    bad = []
    for field in ['traffic', 'excess', 'energy', 'exposure', 'credit', 'max_delay',
                  'selected_bits', 'success_bits', 'jain', 'dual_l1', 'backup']:
        edited = trace.copy()
        j = F.index(field)
        if field.endswith('_bits'):
            edited[0,j] = int(edited[0,j]) ^ 1
        else:
            edited[0,j] += 1
        # Update the digest to exercise the physical checks themselves.
        try:
            verify(dict(row, trace=hashlib.sha256(edited.tobytes()).hexdigest()), edited)
        except ValueError:
            bad.append(field)
        else:
            raise ValueError(f'Missed injected fault in {field}')
    for field in ['joint', 'five']:
        try:
            verify(dict(row, **{field: 1-row[field]}), trace)
        except ValueError:
            bad.append(field)
        else:
            raise ValueError(f'Missed injected fault in {field}')
    return bad


def audit(jobs):
    files = {f.stem for f in jobs.glob('*.npz')}
    require(files == {f.stem for f in jobs.glob('*.json')}, 'unpaired archives')
    expected = {f'{ds}_{seed}' for ds in C for seed in range(9101, 9113)}
    pilot = files == {'c10_9000'}
    require(pilot or files == expected, f'grid mismatch, missing {sorted(expected-files)}')
    totals = Counter()
    faults = None
    for key in sorted(files):
        ds, seed = key.split('_')
        rows = json.loads((jobs / (key+'.json')).read_text())
        with np.load(jobs / (key+'.npz'), allow_pickle=False) as z:
            names = list(z['names'])
            require(set(names) == METHODS and len(names) == len(rows) == len(METHODS),
                    'method coverage')
            require(list(z['fields']) == F, 'trace field order')
            arr = z['trace']
        require(len(arr) == len(names), 'trace count')
        for row, tr, name in zip(rows, arr, names):
            require([row['dataset'], row['seed'], row['method']] == [ds, int(seed), name],
                    'row metadata mismatch')
            try:
                totals.update(verify(row, tr))
            except ValueError as err:
                raise ValueError(f'{key} {name} {err}') from err
            if not faults:
                faults = mutations(row, tr)
    return dict(status="PASS", pilot=pilot, counts=dict(totals), detected_mutations=faults,
                absolute_tolerance=EPS, lte_members_sha256=LTE_SHA256,
                scope="Conditional replay of guard, fallback, LTE service, costs, dual prices and targets. "
                      "Does not reconstruct rankings, train CNNs or validate predictive accuracy.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=Path, default=Path('../cnn_jobs'))
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    report = json.dumps(audit(args.jobs), indent=2, sort_keys=True)
    print(report)
    if args.out:
        args.out.write_text(report+'\n')
