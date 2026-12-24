"""Post hoc replay at the onset of the six original controller stalls.

Run python agerecovery.py after preparing the fixed-feature datasets and
verifying ageaudit.py. Run with --write to generate fresh CSV files.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from ageaudit import ROOT, N, D, T, LIMIT, lower, dump_csv, np
import experiment as ex
from head import check_frozen


class Recovery(ex.Actor):
    """Same actor before loss of next-slot age feasibility. No age veto afterwards."""
    def __init__(self,name,seed):
        super().__init__(name,seed)
        self.switched = False

    def choose(self, o, ptx, pcomp, remaining, rot, limit, margin):
        if not self.switched:
            if lower(o['age'],7,D)[0] <= LIMIT:
                return super().choose(o,ptx,pcomp,remaining,rot,limit,margin)
            self.switched = True
        self.active = False
        available = np.flatnonzero(o['available'])
        order = available[np.argsort(-o['age'][available],kind='stable')]
        for k in (7,6,5):
            if len(order)<k:
                continue
            s = order[:k]
            dur, en = ex.allocation(s,1,o,ptx,pcomp)
            reserve = .08+margin*en
            if ((k+1)*ex.P<=limit[0] and .03*k<=limit[4] and
                ex.CTRL+margin*dur.max()<=o['deadline'] and
                (reserve<=remaining[s]).all() and reserve.sum()<=limit[2]):
                return s,1
        return np.array([],int),1


def run():
    check_frozen()
    with open('results/head.csv',newline='') as f:
        original = [r for r in csv.DictReader(f)
                    if r['method']=='C-FedLAC' and not int(r['joint'])]
    assert len(original)==6
    rows, rounds=[],[]
    for record in original:
        ds, seed = record['dataset'],int(record['seed'])
        world=ex.sample_world(ds,seed)
        old=ex.P,ex.CTRL,ex.Actor
        try:
            ex.P=240*world['c']*4/1e6
            ex.CTRL=.34188+8*ex.P/40
            initial,first=ex.run(world,'nominal','C-FedLAC')
            assert initial['fingerprint']==record['fingerprint']
            assert sha256(first.astype('<f8').tobytes()).hexdigest()==record['trace_sha256']
            ex.Actor=Recovery
            revised,second=ex.run(world,'nominal','C-FedLAC')
        finally:
            ex.P,ex.CTRL,ex.Actor=old
        # An execution matches the factual trajectory until the first switch.
        idx=np.flatnonzero(first[:,1]==0)[0]
        assert idx==11 and not first[idx:,1].any()
        np.testing.assert_array_equal(first[:idx],second[:idx])
        assert second[idx,1]>0
        # Independently obtain the per-slot lower bounds at the switch.
        ids=((first[:idx,16].astype(np.int64)[:,None]>>np.arange(N))&1)
        a=idx-(np.arange(1,idx+1)[:,None]*ids).max(0)
        f=lower(a,7,D)
        assert f[0]>LIMIT
        suffix=np.concatenate([f,np.full(T-idx-len(f),f[-1])])
        assert np.all(second[idx:,8]*N*D+1.e-8>=suffix)
        np.testing.assert_allclose(second[idx:,8]*N*D,suffix,rtol=0,atol=1.e-8)
        assert np.all(second[idx:,2]==1) and np.all(second[idx:,1]==7)
        assert not second[:,4].any() and revised['joint']==1
        rows.append(dict(dataset=ds,seed=seed,switch=idx+1,age_before=initial['exposure'],
                         age_after=revised['exposure'],max_slot_age=second[:,8].max(),
                         age_exceedances=int((second[:,8]>.30+1.e-10).sum()),
                         deliveries_before=int(first[:,3].sum()),deliveries_after=int(second[:,3].sum()),
                         accuracy_before=initial['accuracy'],accuracy_after=revised['accuracy'],
                         joules_before=initial['energy'],joules_after=revised['energy'],
                         jain_after=revised['jain'],hard=revised['hard'],five=revised['five'],
                         service=revised['service'],joint=revised['joint'],fingerprint=revised['fingerprint'],
                         trace_sha256=sha256(second.astype('<f8').tobytes()).hexdigest()))
        for line in second:
            r=dict(zip(ex.COLUMNS,line.tolist()))
            for key in ['round','selected','epochs','goodput','miss','selected_bits','success_bits']:
                r[key]=int(r[key])
            rounds.append(dict(dataset=ds,seed=seed,**r))
    check_frozen()
    return rows,rounds


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('age'))
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    if not __debug__: raise RuntimeError('Do not disable assertions')
    rows,rounds=run()
    for file,table in [('recovery.csv',rows),('recovery_rounds.csv',rounds)]:
        path=args.out/file
        data=dump_csv(table).encode('utf-8')
        if args.write:
            path.write_bytes(data)
        elif path.read_bytes()!=data:
            raise ValueError('Different output '+str(path))
    print('Verified six paired replays, including the original 11-slot prefixes.')
