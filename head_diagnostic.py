"""Reconstruct the exposure obstruction in unsuccessful head-size C-FedLAC runs.

Run python head_diagnostic.py after head.py. This is a post hoc diagnostic.
The optimistic test ignores radio, battery constraints and profile rankings.
It permits any subset of seven out of 50 clients.
"""
import csv
import hashlib
from pathlib import Path

import experiment as ex
import numpy as np
from head import check_frozen


def diagnose(rec):
    dataset, seed = rec['dataset'], int(rec['seed'])
    world = ex.sample_world(dataset, seed)
    original = ex.P, ex.CTRL
    try:
        ex.P = world['c'] * 240 * 4 / 1e6
        ex.CTRL = .34188 + 8 * ex.P / 40
        row, tr = ex.run(world, 'nominal', 'C-FedLAC')
    finally:
        ex.P, ex.CTRL = original
    assert row['fingerprint'] == rec['fingerprint']
    digest = hashlib.sha256(tr.astype('<f8', copy=False).tobytes()).hexdigest()
    assert digest == rec['trace_sha256']
    age = np.zeros(ex.N, dtype=int)
    cap = int(ex.PROFILES[:, 0].max())
    for i, entry in enumerate(tr):
        sent = (int(entry[16]) >> np.arange(ex.N)) & 1
        # Resetting the seven highest ages minimises the resulting exposure.
        min_exposure = np.sort(np.maximum(age + 1 - 8, 0))[:-cap].sum() / (8 * ex.N)
        if min_exposure > .30 + 1e-10:
            assert (tr[i:, 1] == 0).all()
            return dict(dataset=dataset, seed=seed, round=i+1, cap=cap,
                        min_exposure=min_exposure, limit=.30, idle_tail=len(tr)-i,
                        prior_idle=int((tr[:i, 1] == 0).sum()))
        age += 1
        age[sent == 1] = 0
    raise ValueError(f'No exposure obstruction for {dataset}, seed {seed}')


if __name__ == '__main__':
    check_frozen()
    with Path('results/head.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['method'] == 'C-FedLAC']
    keys = [(r['dataset'], int(r['seed'])) for r in rows]
    assert keys == [(ds, seed) for ds in ex.CFG['datasets'] for seed in ex.CFG['seeds']]
    failed = [diagnose(r) for r in rows if not int(r['joint'])]
    with Path('results/head_diagnostic.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(failed[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(failed)
    print('Verified exposure obstruction for all', len(failed), 'unsuccessful C-FedLAC runs.')
