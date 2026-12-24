"""Audit LTE deferrals and tally existing paired tests with the two proxies omitted.

From computer-networks run python -m probes.probe to verify or add --write to
regenerate the three companion files. The radio module fetches the pinned LTE
archive unless it is already cached. No access to training code is required.
"""
import argparse
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from extended.radio_audit import bits, resources

OUT = Path(__file__).resolve().parent
DATA = Path('extended/results')
PACKET = {'c10': 258536, 'c100': 293456, 'tiny': 332256}
FOCUS = ('C-FedLAC', 'ELCS', 'FedCSGreedy')
SEEDS = range(9101, 9113)


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def classify(z, dataset, seed, method, study):
    """Assess the archived proposal and the oldest-first fallback at each step."""
    identity = (study, dataset, seed, method)
    cpu, tx, work, battery, lagged, measured = resources(seed)
    offer, dispatch = (bits(z[f + '_bits']) for f in ('proposed', 'selected'))
    check(offer.shape == dispatch.shape == (100, 50), identity)
    check(np.array_equal(dispatch.sum(1), z['requested']), identity)
    packet = PACKET[dataset] / 1e6
    h = .34188 + 8 * packet / 40
    sec = 8e6 * packet / lagged

    # Rebuild pre-round batteries from actual dispatches and measured uplinks.
    air = (sec * dispatch).sum(1)[:, None] * lagged / (10 * measured)
    spent = (.08 + work * cpu + tx * air) * dispatch
    prior = np.vstack([np.zeros(50), spent.cumsum(0)[:-1]])
    remaining = np.maximum(0., battery - prior)
    available = remaining >= .5
    debit = np.minimum(remaining, spent).sum(1)
    check(np.allclose(debit, z['energy'], rtol=0, atol=1.e-10), identity)

    # A request resets age regardless of whether a gradient arrived.
    time = np.arange(1, 101)[:, None]
    last = np.maximum.accumulate(time * dispatch, axis=0)
    age_if_idle = time - np.vstack([np.zeros(50, int), last[:-1]])
    debt = np.maximum(0, age_if_idle - 8)
    check(np.allclose((debt * ~dispatch).sum(1)/400, z['exposure'],
                      rtol=0, atol=1.e-10), identity)
    # Even with every client available, resetting six cannot remove more
    # than the six largest debts. The threshold in unscaled units is 120.
    trapped = np.sort(debt, axis=1)[:, :44].sum(1) > 120

    def failures(mask):
        m = mask.sum(1)
        upload = (sec * mask).sum(1)[:, None] / 10
        t = h + 1.15 * (cpu + upload)
        cost = (.08 + 1.15 * (work * cpu + tx * upload)) * mask
        return dict(
            cardinality=m != 6,
            availability=(mask & ~available).any(1),
            traffic=(m + (m > 0)) * packet > 37.5,
            deadline=(mask & (t > 3.)).any(1),
            excess=np.maximum((t * mask).max(1)/3 - 1, 0) > .04,
            battery=(cost > remaining).any(1),
            energy=cost.sum(1) > 15.,
            credit=.03 * m > .25,
            age=(debt * ~mask).sum(1) > 120)

    rejected = failures(offer)
    backup = np.logical_or.reduce(list(rejected.values()))
    check(np.array_equal(backup, z['backup']), identity)
    if study == 'cnn' and method in FOCUS[1:]:
        for field, flags in rejected.items():
            if field != 'age':
                check(not flags.any(), identity + (field,))
        check(np.array_equal(backup, rejected['age']), identity)

    order = np.argsort(np.where(available, -age_if_idle, 1), axis=1, kind='stable')
    oldest = np.zeros_like(offer)
    np.put_along_axis(oldest, order[:, :6], True, axis=1)
    oldest &= available
    invalid = np.logical_or.reduce(list(failures(oldest).values()))
    accepted = np.where(backup[:, None], oldest & ~invalid[:, None], offer)
    check(np.array_equal(accepted, dispatch), identity)
    idle = ~dispatch.any(1)
    check(np.all(~trapped | idle) and np.all(~trapped[:-1] | trapped[1:]), identity)
    first = int(trapped.argmax()) + 1 if trapped.any() else 0
    alone = rejected['age'] & (np.sum(list(rejected.values()), axis=0) == 1)
    return dict(study=study, dataset=dataset, seed=seed, method=method,
                fallbacks=int(backup.sum()), age_only=int(alone.sum()),
                idle=int(idle.sum()), trapped_rounds=int(trapped.sum()),
                first_trapped_round=first,
                **{'fail_'+k: int(v.sum()) for k, v in rejected.items()})


def read_traces(study):
    rows = []
    for path in sorted(DATA.glob(study + '_*.zip')):
        with ZipFile(path) as archive:
            for member in sorted(archive.namelist()):
                if not member.endswith('.npz'):
                    continue
                ds, seed = Path(member).stem.split('_')
                with np.load(BytesIO(archive.read(member)), allow_pickle=False) as tape:
                    names, fields, trace = tape['names'], tape['fields'], tape['trace']
                    for name, tr in zip(names, trace, strict=True):
                        record = dict(zip(fields, tr.T, strict=True))
                        rows.append(classify(record, ds, int(seed), str(name), study))
    keys = {(r['dataset'], r['seed'], r['method']) for r in rows}
    methods = {r['method'] for r in rows}
    check(len(methods) == (17 if study == 'cnn' else 3), study)
    check(len(rows) == len(keys) and set(FOCUS) <= methods, study)
    check(keys == {(d, s, m) for d in PACKET for s in SEEDS for m in methods}, study)
    return rows


def proxy_sensitivity():
    """Count already adjusted outcomes. Never change the original Holm families."""
    result = []
    for study in ['nominal', 'matched', 'LTE']:
        lte = study == 'LTE'
        file = DATA / 'contrasts.csv' if lte else Path('results/paired.csv')
        with file.open(encoding='utf-8') as stream:
            records = [r for r in csv.DictReader(stream)
                       if r['family'] == ('primary' if lte else 'main')
                       and r['experiment' if lte else 'scenario'] == study]
        for metric in ('joint', 'accuracy', 'energy', 'jain', 'goodput', 'miss'):
            counts = dict(reference=0, comparator=0, identical=0, inconclusive=0)
            pairs = set()
            for r in records:
                if r['metric'] != metric:
                    continue
                name = r['baseline']
                key = (r['dataset'], name)
                check(key not in pairs, (study, metric, key))
                pairs.add(key)
                if name in ('ELCS', 'Hermes'):
                    continue
                label = r['winner']
                if float(r['p_holm']) <= .05:
                    signed = float(r['difference']) * (-1 if metric in ('energy','miss') else 1)
                    check(signed != 0 and label == ('C-FedLAC' if signed > 0 else name), r)
                    counts['reference' if signed > 0 else 'comparator'] += 1
                else:
                    check(label in ('identical','inconclusive'), r)
                    counts[label] += 1
            check(all(sum(a == d for a, _ in pairs) == 11 and
                      all((d, b) in pairs for b in ('ELCS','Hermes')) for d in PACKET)
                  and len(pairs) == 33 and sum(counts.values()) == 27, (study, metric))
            result.append(dict(study=study, metric=metric, **counts))
    return result


def csv_bytes(rows):
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode('utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write', action='store_true', help='regenerate companion files')
    args = p.parse_args()
    traces = []
    totals = {}
    for study in ('cnn','repair'):
        obs = read_traces(study)
        traces.extend(obs)
        totals[study] = {'rounds_checked': 100 * len(obs)}
        for name in sorted({r['method'] for r in obs}):
            selected = [r for r in obs if r['method'] == name]
            counts = {k: sum(r[k] for r in selected)
                      for k in ('fallbacks','age_only','idle','trapped_rounds')}
            starts = [r['first_trapped_round'] for r in selected if r['first_trapped_round']]
            totals[study][name] = dict(**counts, trapped_runs=len(starts),
                onset_counts={str(t): starts.count(t) for t in sorted(set(starts))})
    files = {'fallback_runs.csv': csv_bytes(traces),
             'fallback_totals.json': (json.dumps(totals, indent=2)+'\n').encode(),
             'without_proxies.csv': csv_bytes(proxy_sensitivity())}
    for filename, content in files.items():
        path = OUT/filename
        if args.write:
            path.write_bytes(content)
        check(path.read_bytes() == content, filename)
    print('Verified 720 runs, 72,000 rounds and 18 tallies excluding two proxy controls.')


if __name__ == '__main__':
    main()
