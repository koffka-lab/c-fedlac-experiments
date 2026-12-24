"""Exact age-only audit of existing traces. Run from the manuscript directory.

python ageaudit.py                         # verify saved tables, no image downloads
python ageaudit.py --rerun-head            # also rerun the 36 C-FedLAC head controls
python ageaudit.py --rerun-head --write    # regenerate the archived outputs

The first two commands never modify the archived files. Use Python without -O.
The optional head rerun requires the prepared features used by experiment.py.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import itertools
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

N, D, T, LIMIT = 50, 8, 100, 120   # integer threshold 0.30 * 8 * 50
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))


def lower(ages, k, d):
    """Integer numerators of minimal future charges, including the steady tail."""
    a = np.sort(ages, axis=-1)[..., ::-1]
    n = a.shape[-1]
    reset = np.arange(n)//k
    out = []
    for j in range(1, (n+k-1)//k+1):
        r = min(j*k, n)
        out.append(np.maximum(0, reset[:r]-d).sum()
                   + np.maximum(0, a[..., r:]+j-d).sum(axis=-1))
    return np.stack(out, axis=-1)


def exact_check():
    """All small schedules and sorted states plus one reachable 50-client witness."""
    n = 5
    states = np.array(list(itertools.combinations_with_replacement(range(6), n)))[:, ::-1]
    counts = []
    for k in range(1, n+1):
        h = (n+k-1)//k
        actions = [s for s in itertools.product((0, 1), repeat=n) if sum(s) <= k]
        plans = np.array(list(itertools.product(actions, repeat=h)), dtype=bool)
        # Age after slot j equals j-last request. With no request it is initial+j.
        steps = np.arange(1, h+1)[:, None]
        last = np.maximum.accumulate(plans*steps, axis=1)
        target = lower(states, k, 1)
        for a, val in zip(states, target):
            path = steps - last + (last == 0)*a
            demand = np.maximum(0, path-1).sum(axis=2)
            assert np.array_equal(demand.min(0), val)
            assert np.any((demand == val).all(axis=1))
        # Independent reset-by-reset implementation in a fixed initial ordering.
        b = states.copy()
        for j in range(2*h+2):
            b += 1
            b[:, (np.arange(k)+j*k) % n] = 0
            assert np.array_equal(np.maximum(0, b-1).sum(1), target[:, min(j,h-1)])
        counts.append(len(plans))
    a = np.zeros(N, int)
    for ids in [range(7),range(7,14),range(14,21)]+[range(15,22)]*8:
        a += 1
        a[list(ids)] = 0
        assert np.maximum(0,a-D).sum() <= LIMIT
    witness = lower(a,7,D)
    assert list(witness[:2]) == [120,121]
    return dict(states=len(states), schedules_by_k=counts,
                state_schedule_pairs=len(states)*sum(counts),
                example_charge_numerators=witness.tolist())


def dump_csv(rows):
    f = StringIO()
    out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    return f.getvalue()


def replay_head():
    import experiment as ex
    from head import check_frozen
    check_frozen()
    saved = []
    with open('results/head.csv',newline='') as f:
        for r in csv.DictReader(f):
            if r['method'] != 'C-FedLAC':
                continue
            ds, seed = r['dataset'], int(r['seed'])
            w = ex.sample_world(ds, seed)
            old = ex.P, ex.CTRL
            try:
                ex.P = w['c']*240*4/1e6
                ex.CTRL = .34188+8*ex.P/40
                row, tr = ex.run(w, 'nominal', 'C-FedLAC')
            finally:
                ex.P, ex.CTRL = old
            assert row['fingerprint'] == r['fingerprint']
            assert sha256(tr.astype('<f8',copy=False).tobytes()).hexdigest() == r['trace_sha256']
            saved.append(dict(dataset=ds, seed=seed, trace_sha256=r['trace_sha256'],
                              masks=' '.join(str(int(x)) for x in tr[:,16])))
    assert len(saved)==36
    return dump_csv(saved)


def batch(label, ds, seeds, names, x, cols, k):
    """Each block has one seed and method per row, with 100 dispatches per row."""
    assert x.shape[:2]==(len(seeds),T) and len(seeds)==len(names)
    sent = x[...,list(cols).index('selected_bits')].astype(np.int64)
    assert np.all((sent>=0)&(sent<2**N))
    selected = ((sent[...,None] >> np.arange(N)) & 1).astype(bool)
    assert np.all(selected.sum(-1)<=k)
    steps = np.arange(1,T+1)[:,None]
    age = steps-np.maximum.accumulate(steps*selected,axis=1)
    charges = np.maximum(0,age-D).sum(-1)
    if 'exposure' in cols:
        np.testing.assert_allclose(charges/(N*D),x[...,list(cols).index('exposure')],rtol=0,atol=1e-10)
    start = np.concatenate((np.zeros_like(age[:,:1]),age[:,:-1]),axis=1)
    floor = lower(start,k,D)
    # In the same relaxation, combine past realised costs with minimal
    # future costs. Each term is in integer multiples of 1/(N*D).
    remaining = T-np.arange(T)
    future = (floor*(np.arange(floor.shape[-1])<remaining[:,None])).sum(axis=-1)
    future += floor[...,-1]*np.maximum(0,remaining-floor.shape[-1])
    best_total = np.cumsum(charges,axis=1)-charges+future
    assert np.all(np.diff(best_total,axis=1)>=0)
    assert np.all(best_total[:,-1]<=charges.sum(axis=1))
    # No extrapolation of a warning beyond the observed 100-round horizon.
    bad = (floor > LIMIT) & (np.arange(T)[:,None]+np.arange(floor.shape[-1]) < T)
    for i, (seed,name) in enumerate(zip(seeds,names)):
        immediate = np.flatnonzero(bad[i,:,0])
        horizon = np.flatnonzero(bad[i].any(-1))
        # Zero for absent event. All other indices count from one.
        one = 1+int(immediate[0]) if len(immediate) else 0
        early = 1+int(horizon[0]) if len(horizon) else 0
        j = 1+int(np.argmax(bad[i,early-1])) if early else 0
        ever = np.flatnonzero(sent[i])
        idle = int(ever[-1])+2 if len(ever) else 1
        idle = idle if idle<=T else 0
        assert not np.any((sent[i]>0)&(charges[i]>LIMIT))
        if early:
            assert early<=one<=early+j-1 and idle and idle<=one
        else:
            assert not one
        average = np.flatnonzero(best_total[i]>T*LIMIT)
        earliest_average = 1+int(average[0]) if len(average) else 0
        yield dict(study=label,dataset=ds,seed=int(seed),method=str(name),k=k,
                   first_warning=early,unavoidable_by=early+j-1 if early else 0,
                   first_immediate=one,advance=one-early,first_terminal_idle=idle,
                   first_warning_before_idle=int(bool(early and early<idle)),
                   lead_states=int((bad[i].any(-1)&~bad[i,:,0]).sum()),
                   idle_slots=int((sent[i]==0).sum()),
                   first_mean_failure=earliest_average,
                   best_at_warning=int(best_total[i,early-1]) if early else -1,
                   actual_age_sum=int(charges[i].sum()))


def study(head):
    # Only methods enforcing the strict age screen. Overload precludes all
    # dispatches of five or more clients under the traffic screen.
    for f in sorted(Path('results/traces').glob('*.npz')):
        ds,sc=f.stem.split('_')
        if sc=='overload': continue
        with np.load(f) as d:
            methods=d['methods']
            keep = methods!='NoGuard' if sc=='matched' else np.isin(
                methods,['C-FedLAC','PPO-L','UniformMenu','NoAge','NoDual'])
            z=d['values'][:,keep]
            yield from batch(sc,ds,np.repeat(d['seeds'],keep.sum()),np.tile(methods[keep],len(z)),
                             z.reshape(-1,T,z.shape[-1]),d['columns'],6 if sc=='matched' else 7)
    with open('results/head.csv',newline='') as f:
        lookup={(r['dataset'],r['seed']):r['trace_sha256'] for r in csv.DictReader(f)
                if r['method']=='C-FedLAC'}
    for r in csv.DictReader(StringIO(head)):
        assert lookup.pop((r['dataset'],r['seed']))==r['trace_sha256']
        x=np.array(r['masks'].split(),np.int64)[None,:,None]
        yield from batch('head',r['dataset'],[r['seed']],['C-FedLAC'],x,['selected_bits'],7)
    assert not lookup
    for family in ('cnn','repair','transfer'):
        for f in sorted(Path('extended/results').glob(family+'_*.zip')):
            with ZipFile(f) as z:
                for n in sorted(z.namelist()):
                    if not n.endswith('.npz'): continue
                    ds,seed=Path(n).stem.split('_')
                    with np.load(BytesIO(z.read(n))) as d:
                        yield from batch(family,ds,[int(seed)]*len(d['names']),d['names'],
                                         d['trace'],d['fields'],6)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    p.add_argument('--rerun-head',action='store_true')
    p.add_argument('--out',type=Path,default=Path('age'))
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O for audit checks')
    def record(filename, data):
        target=args.out/filename
        if args.write:
            args.out.mkdir(exist_ok=True,parents=True)
            target.write_bytes(data.encode('utf-8'))
        elif target.read_bytes()!=data.encode('utf-8'):
            raise ValueError('Mismatch in '+str(target))
    checks=exact_check()
    if args.rerun_head:
        head=replay_head()
        record('masks.csv',head)
    else:
        head=(args.out/'masks.csv').read_text()
    rows=list(study(head))
    assert len({(r['study'],r['dataset'],r['seed'],r['method']) for r in rows})==len(rows)
    assert Counter(r['study'] for r in rows)==dict(
        nominal=180, exact=180, tight=180, shock=180, matched=504,
        head=36, cnn=612, repair=108, transfer=108)
    record('events.csv',dump_csv(rows))
    groups={}
    for r in rows:
        for key in [r['study'],r['study']+' / '+r['method'],'total']:
            a=groups.setdefault(key,Counter())
            a['runs']+=1
            a['warn']+=int(bool(r['first_warning']))
            a['advance']+=int(bool(r['advance']))
            a['before_idle']+=r['first_warning_before_idle']
            a['idle_tail']+=int(bool(r['first_terminal_idle']))
            a['same']+=int(bool(r['first_warning']) and r['first_warning']==r['first_terminal_idle'])
            a['late']+=int(r['first_warning']>r['first_terminal_idle'])
            if r['first_terminal_idle'] and not r['first_warning']:
                assert r['first_terminal_idle']==T and r['idle_slots']>=1
            a['lead_states']+=r['lead_states']
            a['mean_feasible_at_warning']+=int(bool(r['first_warning']) and r['best_at_warning']<=T*LIMIT)
            a['mean_lost_before_end']+=int(bool(r['first_mean_failure']))
            a['actual_mean_failures']+=int(r['actual_age_sum']>T*LIMIT)
            a['longest_advance']=max(a['longest_advance'],r['advance'])
    record('summary.json',json.dumps(dict(exhaustive=checks,counts=groups),sort_keys=True,indent=2)+'\n')
    tab=[]
    for key, name in [('exact','Exact'),('nominal','Nominal'),('tight','Tight'),('shock','Shock'),
                      ('matched','Matched'),('head','Weights only'),('cnn','LTE'),
                      ('repair','Four reserved slots'),('transfer','LTE price controls'),('total','Total')]:
        if key=='total': tab.append(r'\midrule')
        g=groups[key]
        assert g['warn']==g['before_idle']+g['same']+g['late']
        tab.append(' & '.join([name]+[str(g[c]) for c in
            ('runs','idle_tail','warn','before_idle','same','late')])+r' \\')
    record('table.tex','\n'.join(tab)+'\n')
    print(checks)
    print('Verified',dict(groups['total']))


if __name__=='__main__':
    main()
