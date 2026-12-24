"""Case-level service, trace concentration and family sensitivity for archived runs.
From package root: python -B outcomes/audit.py [--write] [--radio]
"""
import argparse
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from math import comb
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
CFG = json.loads((ROOT / 'protocol.json').read_text())
CHOICES = json.loads((ROOT / 'extended/results/choices.json').read_text())
PRICES = [7.5, 9., 10.5]
STUDIES = {
    'LTE': ('extended/results/cnn_*.zip', 612),
    'repair': ('extended/results/repair_*.zip', 108),
    'transfer': ('extended/results/transfer_*.zip', 108),
    'long': ('horizon/results/test_*.zip', 180),
    'age': ('safety/results/*.zip', 216),
    'price': ('extended/results/price_*.zip', 648),
    'tuned': ('extended/results/tuned_*.zip', 108),
}
TOL = 1.e-10


def csv(df):
    return df.to_csv(index=False, float_format='%.12g', lineterminator='\n')


def store(name, content, write):
    path = OUT / name
    data = content.encode()
    if write:
        path.write_bytes(data)
    elif path.read_bytes() != data:
        raise ValueError('Regenerated content differs in ' + name)
    print(name, len(data), 'bytes')


def catalog(args):
    """Only identifiers and sample counts are retained. Never fetch raw measurements."""
    if args.radio:
        from extended import radio
        if not radio.CACHE.is_file():
            raise FileNotFoundError('Prepare the pinned LTE archive or omit --radio')
        entries = [dict(index=i, source=f, ordinal=k, samples=len(x))
                   for i, (f, k, x) in enumerate(radio.traces())]
        store('sources.csv', csv(pd.DataFrame(entries)), args.write)
        for first, blocks in [(9101, 1), (21101, 4), (23101, 1)]:
            for s in range(first, first + 12):
                for j in range(blocks):
                    assert np.array_equal(assign(s, j), radio.assignment(s + j * 10**6))
    rows = pd.read_csv(OUT / 'sources.csv')
    assert rows['index'].tolist() == list(range(72)) and rows.samples.sum() == 73588
    assert not rows.duplicated(['source', 'ordinal']).any()
    return rows.to_dict('records')


@lru_cache(None)
def assign(seed, segment):
    return np.random.default_rng(seed + 530000 + segment * 10**6).permutation(72)[:50]


def primary():
    """Principal synthetic trajectories, including the separate ablations."""
    for task in CFG['datasets']:
        for scenario in CFG['scenarios']:
            with np.load(ROOT / f'results/traces/{task}_{scenario}.npz') as b:
                assert list(b['methods']) == CFG['methods'] and list(b['seeds']) == CFG['seeds']
                v, cols = b['values'], b['columns']
                for i, seed in enumerate(CFG['seeds']):
                    for j, method in enumerate(CFG['methods']):
                        yield scenario, task, seed, method, dict(zip(cols, v[i,j].T))


def extensions():
    for study, (pattern, expected) in STUDIES.items():
        count = 0
        for name in sorted(ROOT.glob(pattern)):
            with ZipFile(name) as z:
                for filename in sorted(k for k in z.namelist() if k.endswith('.npz')):
                    rows = json.loads(z.read(filename[:-4] + '.json'))
                    with np.load(BytesIO(z.read(filename))) as f:
                        fields, traces = f['fields'], f['trace']
                        ledger = f['ledger'] if 'ledger' in f else None
                    assert len(traces) == len(rows)
                    for i, r in enumerate(rows):
                        ds, seed = r['dataset'], r['seed']
                        assert filename == f'{ds}_{seed}.npz'
                        blob = traces[i].tobytes()
                        if ledger is not None:
                            blob += ledger[i].tobytes()
                        assert hashlib.sha256(blob).hexdigest() == r['trace']
                        method, label = r.get('method'), study
                        if study == 'tuned':
                            if seed not in range(10101, 10113):
                                continue
                            b = PRICES[CHOICES[ds].index(r['coefficient'])]
                            label = 'budget' + str(b)
                        if study == 'price':
                            label = 'budget' + str(r['allowance'])
                        if study == 'age':
                            method += '-' + r['rule']
                        if study == 'long' and method == 'Static4':
                            method = 'Calibrated'
                        count += 1
                        v = dict(zip(fields, traces[i].T))
                        yield label, ds, seed, method, v
                        if study == 'LTE' and method in ('C-FedLAC', 'NoDual'):
                            # The short price trial reused these two arms verbatim.
                            yield 'transfer', ds, seed, method, v
        assert count == expected, (study, count, expected)


def bits(x):
    assert np.all((x >= 0) & (x < (1 << 50)) & (x == np.floor(x)))
    return ((x.astype('int64')[:, None] >> np.arange(50)) & 1).astype(bool)


def run_stats(study, ds, seed, method, v, sources, failed):
    """Reconstruct the separate request and successful-update clocks from integer masks."""
    sent, got = bits(v['selected_bits']), bits(v['success_bits'])
    n = len(sent)
    assert n == (400 if study == 'long' else 100)
    t = np.arange(1, n+1)
    assert np.all(got <= sent)
    attempted, returned = sent.sum(1), got.sum(1)
    assert np.array_equal(attempted, v.get('requested', v.get('selected')))
    assert np.array_equal(returned, v['goodput'])
    req = t[:, None] - np.maximum.accumulate(t[:, None] * sent, axis=0)
    wait = t[:, None] - np.maximum.accumulate(t[:, None] * got, axis=0)
    a = np.maximum(req - 8, 0).sum(1) / 400
    assert np.max(abs(a - v['exposure'])) < TOL
    losses = sent & ~got
    assert np.array_equal(v['miss'], losses.any(1))
    if study in ('LTE', 'repair', 'transfer', 'long', 'age'):
        for slot, client in zip(*np.where(losses)):
            j, idx = divmod(int(slot), 100)
            trace = sources[assign(seed, j)[client]]
            failed.append(dict(study=study, dataset=ds, seed=seed, method=method,
                               round=slot+1, client=client, segment=j+1, block=idx+1,
                               source=trace['source'], ordinal=trace['ordinal'],
                               timing='start' if slot == 0 else ('switch' if idx == 0 else 'interior')))
    joules = v['energy'].sum()
    cap = (float(study[6:]) if study.startswith('budget')
           else 3.75 if study in ('transfer', 'long') else 15.)
    traffic_cap = 5 * 4.351528 if study == 'overload' else 37.5
    five = all(v[k].mean() <= upper + TOL for k, upper in
               zip(['traffic', 'excess', 'energy', 'exposure', 'credit'],
                   [traffic_cap, .04, 15, .3, .25]))
    floor = got.sum() >= 5*n
    counts = got.sum(0)
    jain = got.sum()**2 / max(1, 50*(counts @ counts))
    assert abs(jain - v['jain'][-1]) < TOL
    base = five and floor and not losses.any()
    energy_ok = joules <= n*(cap + TOL)
    interior = (np.arange(n) % 100) != 0
    clean = five and floor and not losses[interior].any()
    return dict(study=study, dataset=ds, seed=seed, method=method, rounds=n,
                base=int(base), joint=int(base and energy_ok), age_fail=int(a.mean() > .3+TOL),
                floor_fail=int(not floor), energy_fail=int(not energy_ok), age_charge=a.mean(),
                attempts=sent.sum(), delivered=got.sum(), lost=losses.sum(), idle=(attempted == 0).sum(),
                lost_start=losses[0].sum(), lost_switch=losses[100::100].sum(),
                base_ignore_boundary=int(clean), joint_ignore_boundary=int(clean and energy_ok),
                joules=joules, joules_per_return=joules/got.sum() if got.any() else np.nan,
                jain=jain, min_count=counts.min(), unserved=(counts == 0).sum(),
                max_request_age=req.max(), max_delivery_age=wait.max(),
                request_p95=np.quantile(req, .95, method='inverted_cdf'),
                delivery_p95=np.quantile(wait, .95, method='inverted_cdf'))


def service(args):
    sources = catalog(args)
    failed = []
    records = [run_stats(*r, sources, failed) for stream in [primary(), extensions()] for r in stream]
    key = ['study','dataset','seed','method']
    runs = pd.DataFrame(records).sort_values(key).reset_index(drop=True)
    assert not runs.duplicated(key).any() and len(runs) == 5292
    assert (runs.groupby(['study','dataset','method']).size() == 12).all()
    failures = pd.DataFrame(failed).sort_values(key+['round','client']).reset_index(drop=True)
    store('cases.csv', csv(runs), args.write)
    store('lost.csv', csv(failures), args.write)
    pooled = []
    for (study, method), group in runs.groupby(['study','method']):
        assert len(group) == 36
        for label, x in [('all',group), ('pass',group[group.joint == 1])]:
            if x.empty:
                continue
            pooled.append(dict(study=study, method=method, subset=label, n=len(x),
                               base=x.base.sum(), joint=x.joint.sum(), cap_fail=x.energy_fail.sum(),
                               age_fail=x.age_fail.sum(), floor_fail=x.floor_fail.sum(),
                               loss_runs=(x.lost > 0).sum(), lost=x.lost.sum(),
                               lost_start=x.lost_start.sum(), lost_switch=x.lost_switch.sum(),
                               base_ignore_boundary=x.base_ignore_boundary.sum(),
                               joint_ignore_boundary=x.joint_ignore_boundary.sum(),
                               idle_pct=100*x.idle.sum()/x['rounds'].sum(),
                               J_per_round=x.joules.sum()/x['rounds'].sum(),
                               J_per_return=x.joules.sum()/x.delivered.sum() if x.delivered.sum() else np.nan,
                               jain=x.jain.mean(), unserved=x.unserved.sum(),
                               median_p95_request=x.request_p95.median(),
                               median_p95_delivery=x.delivery_p95.median(),
                               median_max_request=x.max_request_age.median(), max_request=x.max_request_age.max(),
                               median_max_delivery=x.max_delivery_age.median(), max_delivery=x.max_delivery_age.max()))
    pooled = pd.DataFrame(pooled)
    store('service.csv', csv(pooled), args.write)
    return runs, pooled, failures


def sign_probability(wins, losses):
    """Binary outcome: conditional exact two-sided binomial on discordances."""
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses)+1))
    return min(1., 2*tail/(2**n))


def holm(values):
    x = np.asarray(values)
    order = np.argsort(x, kind='stable')
    adj = np.empty(len(order))
    adj[order] = np.minimum(1, np.maximum.accumulate(x[order] * np.arange(len(x), 0, -1)))
    return adj


def tests(runs, args):
    """Check original pairings, then expand the Holm scopes without pooling outcomes."""
    tables = []
    for file in ('results/paired', 'extended/results/contrasts', 'extended/results/repair_tests',
                 'extended/results/transfer_tests', 'horizon/results/paired', 'safety/results/paired'):
        x = pd.read_csv(ROOT / (file + '.csv'))
        if 'scenario' in x:
            x = x.rename(columns={'scenario':'experiment', 'cf':'mean'})
            x['reference'] = 'C-FedLAC'
        if 'policy' in x:
            x['reference'] = x.policy + '-mean'
            x['baseline'] = x.policy + '-strict'
            x['family'] = 'age'
            x['p_holm'] = x.p_holm9
        tables.append(x)
    x = pd.concat(tables, ignore_index=True).rename(columns={'experiment':'study'})
    # Include the nominal cumulative score as its own endpoint.
    rewards = pd.read_csv(ROOT / 'score/reward.csv')
    ref = rewards[rewards.method == 'C-FedLAC'].set_index('dataset').mean_score
    scores = rewards[rewards.method.isin(CFG['baselines'])].copy()
    scores['mean'] = scores.dataset.map(ref)
    scores['difference'] = scores['mean'] - scores.mean_score
    scores = scores.rename(columns={'method':'baseline', 'mean_score':'other',
                                    'p_vs_actor':'p', 'p_holm11':'p_holm'})
    scores = scores.assign(study='nominal', family='main', metric='score', reference='C-FedLAC')
    x = pd.concat([x, scores], ignore_index=True)
    keys = ['study','family','metric','dataset','reference','baseline']
    assert len(x) == 2592 and not x.duplicated(keys).any() and x.p.between(0, 1).all()
    x = x.sort_values(keys).reset_index(drop=True)
    for col in ['both', 'ref_only', 'alt_only', 'neither']:
        x[col] = pd.Series(pd.NA, dtype='Int64', index=x.index)
    # Reconstruct each binary contrast from the two trajectories for each paired seed.
    binary = x.metric.isin(['joint', 'base_joint'])
    cube = runs.set_index(['study','dataset','method','seed']).sort_index()
    for j, row in x[binary].iterrows():
        field = 'joint' if row.metric == 'joint' else 'base'
        a = cube.loc[(row.study,row.dataset,row.reference),field]
        b = cube.loc[(row.study,row.dataset,row.baseline),field]
        assert len(a) == 12 and a.index.equals(b.index)
        assert abs(row['mean'] - 100*a.mean()) < 1.e-8 and abs(row.other - 100*b.mean()) < 1.e-8
        u, v = int((a > b).sum()), int((b > a).sum())
        assert abs(row.p - sign_probability(u, v)) < 1.e-12
        x.loc[j, ['both','ref_only','alt_only','neither']] = [
            int((a & b).sum()), u, v, int(((a + b) == 0).sum())]
    x['series'] = x.study.where(~x.study.str.startswith('budget'), 'flex')
    x.loc[x.study.isin(CFG['scenarios']), 'series'] = 'synthetic'
    # Dataset-specific, all datasets at one setting, and all settings in the series.
    scopes = {
        'task': ['study','family','metric','dataset'],
        'tasks': ['study','family','metric'],
        'series': ['series','family','metric'],
        'all_metrics': ['series','family'],
        'all_arms': ['study','metric'],
    }
    for prefix, grouping in scopes.items():
        groups = x.groupby(grouping)['p']
        x['n_'+prefix] = groups.transform('size')
        x['p_'+prefix] = groups.transform(holm)
    check = np.where(x.study == 'age', x.p_tasks, x.p_task)
    assert np.max(abs(x.p_holm - check)) < 1.e-9
    assert np.max(abs((x.p_holm12 - x.p_tasks).dropna())) < 1.e-9
    # Cross-experiment joint sensitivity. The 393 include 54 synthetic ablations and
    # 15 LTE sensitivity contrasts. No case or metric is averaged into another.
    joint = x.metric == 'joint'
    for name, mask, n in [
        ('short_long', x.study.isin(['transfer','long']), 24),
        ('price', x.series.isin(['transfer','long','flex']), 78),
        ('principal', ~x.family.isin(['ablations','sensitivity']), 324),
        ('archive', x.study.notna(), 393),
    ]:
        take = joint & mask
        assert take.sum() == n
        x.loc[take,'p_'+name] = holm(x.loc[take,'p'])
    cols = keys + ['mean','other','difference','both','ref_only','alt_only','neither','p','p_holm']
    for prefix in scopes:
        cols += ['n_'+prefix, 'p_'+prefix]
    cols += ['p_short_long','p_price','p_principal','p_archive']
    store('adjusted.csv', csv(x[cols]), args.write)
    store('joint.csv', csv(x.loc[joint, cols]), args.write)
    return x


def report(runs, pooled, failed, x, args):
    warnings = pd.read_csv(ROOT / 'age/events.csv')
    warn = warnings[warnings.first_warning > 0]
    assert len(warnings) == 2088 and len(warn) == 416
    data = {'warning': dict(n=len(warn), NoAge=int((warn.method == 'NoAge').sum()),
                            median_best_total=float(warn.best_at_warning.median()/400),
                            max_best_total=float(warn.best_at_warning.max()/400))}
    timing = {}
    for study, rows in failed.groupby('study'):
        keys = ['source', 'ordinal', 'block']
        timing[study] = {'lost': len(rows), 'first_round': int((rows['round']==1).sum()),
                         'switch':int((rows.timing=='switch').sum()),
                         'sources':len(rows.drop_duplicates(keys[:2])),
                         'blocks':rows.groupby(keys).size().rename('lost').reset_index().to_dict('records')}
    data['timing'] = timing
    long = runs[runs.study == 'long']
    idx = ['dataset','seed']
    a = long[long.method == 'Feedback'].set_index(idx)
    subset = {}
    for name in ['C-FedLAC','Calibrated','Fixed6','Rotation']:
        b = long[long.method == name].set_index(idx)
        assert a.index.equals(b.index)
        keep = (a.base == 1) & (b.base == 1)
        subgroup = {'n': int(keep.sum())}
        for label, group in [('Feedback',a[keep]),(name,b[keep])]:
            subgroup[label] = {'joint': int(group.joint.sum()),
                               'J_per_round': float(group.joules.sum()/group['rounds'].sum()),
                               'J_per_return': float(group.joules.sum()/group.delivered.sum())}
        subset[name] = subgroup
    data['long_both_base'] = subset
    data['calibrated_idle_pct_on_age_fail'] = sorted(long.loc[
        (long.method == 'Calibrated') & (long.age_fail == 1), 'idle'].div(4).tolist())
    data['families'] = []
    for (study, family, metric), g in x.groupby(['study','family','metric']):
        data['families'].append(dict(study=study, family=family, metric=metric, contrasts=len(g),
                                     reported=int((g.p_holm<=.05).sum()), across_tasks=int((g.p_tasks<=.05).sum()),
                                     across_conditions=int((g.p_series<=.05).sum()),
                                     all_metrics=int((g.p_all_metrics<=.05).sum())))
    # Headline checks and generated rows for the two supplementary tables.
    assert (timing['LTE']['lost'], timing['LTE']['first_round']) == (35,28)
    assert (timing['long']['lost'], timing['long']['first_round'], timing['long']['switch']) == (34,2,21)
    assert subset['Calibrated']['n'] == 20 and data['warning']['NoAge'] == 180
    store('diagnostics.json', json.dumps(data, indent=2, sort_keys=True)+'\n', args.write)
    rows = []
    for name in ['Rotation','C-FedLAC','Feedback','Fixed6','Calibrated']:
        selected = pooled[(pooled.study == 'long') & (pooled.method == name)].set_index('subset')
        u = selected.loc['all']
        tail = '--- & ---'
        if u.joint:
            p = selected.loc['pass']
            tail = f'{p.median_max_delivery:g} & {int(p.max_delivery)}'
        rows.append(f'{name} & {u.J_per_return:.3f} & {u.idle_pct:.2f} & {int(u.age_fail)} & '
                    f'{int(u.floor_fail)} & {int(u.loss_runs)} & {int(u.joint)} & {tail} ' + r'\\')
    store('tails.tex', '\n'.join(rows)+'\n', args.write)
    rows = []
    for label, task in [('CIFAR-10','c10'), ('CIFAR-100','c100'), ('Tiny ImageNet','tiny')]:
        for method in ['C-FedLAC','NoDual','ScoreOnly','Fixed6']:
            r = x[(x.study == 'transfer') & (x.metric == 'joint') & (x.dataset == task)
                  & (x.baseline == method)].iloc[0]
            rows.append(f'{label} & {method} & {r.both+r.ref_only} vs {r.both+r.alt_only} & '
                        f'{r.ref_only} & {r.alt_only} & {r.p_task:.4f} & {r.p_tasks:.4f} ' + r'\\')
    store('short.tex', '\n'.join(rows)+'\n', args.write)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O so audit assertions are active.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Regenerate outputs in outcomes/')
    parser.add_argument('--radio', action='store_true', help='Verify the source catalogue against local LTE archive')
    args = parser.parse_args()
    runs, pooled, lost = service(args)
    tests_all = tests(runs, args)
    report(runs, pooled, lost, tests_all, args)
    print('Verified', len(runs), 'scored histories and', len(tests_all), 'contrasts.')


if __name__ == '__main__':
    main()
