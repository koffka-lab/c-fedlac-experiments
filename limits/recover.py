"""Re-execute six paired classifier-only controls and continuation variants."""
from hashlib import sha256
from collections import Counter
import csv
from limits.history import HEAD, N, T, LIMIT, arguments, decode, output, raw_cost, np
import experiment as ex
from head import check_frozen
from audit import radio

VARIANTS = ("strict7", "strict8", "strict9", "strict10", "mean7", "earlier")
ORIGINAL = ex.Actor


class Replace(ORIGINAL):
    """Retain the actor up to the switch. Thereafter use oldest-first, ties by index."""
    def __init__(self, name, seed, variant, reference):
        super().__init__(name, seed)
        self.variant = variant
        self.reference = reference
        self.start = 10 if variant == "earlier" else 11

    def choose(self, o, ptx, pcomp, battery, rot, limits, q):
        t = o["t"]
        if t < self.start:
            return super().choose(o, ptx, pcomp, battery, rot, limits, q)
        self.active = False
        m, e = 7, 1
        if t == 10:  # Same requested work as the actor, replacing only client IDs.
            m, e = map(int, self.reference[t, 1:3])
        if self.variant.startswith("strict") and t == 11:
            m = int(self.variant[6:])
        pool = np.flatnonzero(o["available"])
        ids = pool[np.argsort(-o["age"][pool], kind="stable")][:m]
        assert len(ids) == m
        after = o["age"] + 1
        after[ids] = 0
        duration, energy = ex.allocation(ids, e, o, ptx, pcomp)
        planned = .08 + q*energy
        # Check physical feasibility even before applying the strict veto.
        assert ex.CTRL+q*duration.max() <= o["deadline"]
        assert planned.sum() <= limits[2] and np.all(planned <= battery[ids])
        assert (m+1)*ex.P <= limits[0]
        # Reserving seven credits per remaining slot certifies the final mean.
        already = self.reference[:self.start, 3].sum()
        if self.start == 10:
            already += int(self.reference[10, 1])
        at12 = int(self.variant[6:]) if self.variant.startswith("strict") else 7
        assert .03*(already+at12+7*(T-12)) <= T*limits[4]
        if self.variant not in ("strict9", "strict10"):
            assert .03*m <= limits[4]
        if self.variant != "mean7" and raw_cost(after) > LIMIT:
            return np.empty(0, dtype=int), 1
        return ids, e


def check(tr, seed, size, name, switch):
    """Independent vectorized resource and service check using the recorded sets."""
    s = decode(tr[:, 16])
    assert np.array_equal(s, decode(tr[:, 17]))
    m = s.sum(-1)
    throughput, cpu, tx, power, battery, factors, _ = radio(seed, "nominal", T)
    step = np.arange(1, T+1)[:, None]
    age = step - np.maximum.accumulate(step*s, axis=0)
    packet = size/1e6
    air = (s*8*packet/throughput).sum(-1)[:, None]/10
    work = cpu*tr[:, 2, None]
    demand = s*(.08 + factors*(air*tx + work*power))
    initial = battery - (demand.cumsum(0)-demand)
    planned = s*(.08 + 1.15*(air*tx + work*power))
    duration = s*(.34188+packet/5 + 1.15*(work+air))
    assert duration.max() <= 12 and planned.sum(-1).max() <= 15
    assert np.all(planned <= initial) and initial.min() >= .5
    assert np.all(tr[:, 4] == 0)
    costs = np.column_stack((packet*(m+(m>0)), np.zeros(T), demand.sum(1),
                             raw_cost(age)/400, .03*m))
    np.testing.assert_allclose(costs, tr[:, 5:10], rtol=0, atol=1e-10)
    for t in range(switch, T):
        proposed = int(name[6:]) if t == 11 and name.startswith("strict") else (
            m[t] if t == 10 else 7)
        ids = np.lexsort((np.arange(N), -age[t-1]))[:proposed]
        expect = np.zeros(N, bool)
        expect[ids] = True
        if name != "mean7" and raw_cost((age[t-1]+1)*~expect) > LIMIT:
            expect[:] = False
        assert np.array_equal(s[t], expect)
    joint = int(m.sum() >= 500 and (costs.mean(0) <= [37.5, .04, 15, .3, .25]).all())
    return joint, float(duration.max()), float(planned.sum(-1).max()), float((initial-demand).min())


def digest(trace):
    return sha256(trace.astype("<f8", copy=False).tobytes()).hexdigest()


def run():
    check_frozen()
    with open("results/head.csv", newline="") as f:
        originals = [r for r in csv.DictReader(f) if r["method"] == "C-FedLAC" and not int(r["joint"])]
    with open("age/recovery.csv", newline="") as f:
        recovery = {(r["dataset"], int(r["seed"])): r for r in csv.DictReader(f)}
    assert len(originals) == len(recovery) == 6
    rows, masks = [], []
    old = ex.P, ex.CTRL, ex.Actor
    try:
        for r in originals:
            ds, seed = r["dataset"], int(r["seed"])
            w = ex.sample_world(ds, seed)
            ex.P = HEAD[ds]/1e6
            ex.CTRL = .34188 + 8*ex.P/40
            ex.Actor = ORIGINAL
            base, prefix = ex.run(w, "nominal", "C-FedLAC")
            assert base["fingerprint"] == r["fingerprint"] and digest(prefix) == r["trace_sha256"]
            assert np.all(prefix[:11, 1] > 0) and np.all(prefix[11:, 1] == 0)
            for label in VARIANTS:
                switch = 10 if label == "earlier" else 11
                ex.Actor = lambda name, s: Replace(name, s, label, prefix)
                result, tr = ex.run(w, "nominal", "C-FedLAC")
                np.testing.assert_array_equal(tr[:switch], prefix[:switch])
                if label == "earlier":
                    np.testing.assert_array_equal(tr[10, 1:3], prefix[10, 1:3])
                if label == "mean7":
                    archive = recovery.pop((ds, seed))
                    assert archive["fingerprint"] == result["fingerprint"]
                    assert digest(tr) == archive["trace_sha256"]
                if label == "strict7":
                    np.testing.assert_array_equal(tr[:, :14], prefix[:, :14])
                joint, delay, joules, battery = check(tr, seed, HEAD[ds], label, switch)
                assert joint == result["joint"]
                rows.append(dict(dataset=ds, seed=seed, variant=label, start=switch+1, joint=joint,
                    original_returns=int(prefix[:, 3].sum()), returns=int(tr[:, 3].sum()),
                    round12_requests=int(tr[11, 1]), round12_age=tr[11, 8],
                    peak_age=tr[:, 8].max(), mean_age=result["exposure"],
                    age_excess_slots=int((tr[:, 8] > .30+1e-10).sum()),
                    peak_credit=tr[:, 9].max(), mean_credit=result["credit"],
                    energy=result["energy"], max_planned_joules=joules, max_planned_delay=delay,
                    min_final_battery=battery, accuracy=result["accuracy"], jain=result["jain"],
                    model=result["fingerprint"], trace_sha256=digest(tr)))
                masks.append(dict(dataset=ds, seed=seed, variant=label,
                    selected_bits=" ".join(str(int(x)) for x in tr[:, 16]),
                    steps=" ".join(str(int(x)) for x in tr[:, 2])))
    finally:
        ex.P, ex.CTRL, ex.Actor = old
    check_frozen()
    assert not recovery
    return rows, masks


def main():
    args = arguments(__doc__)
    rows, masks = run()
    assert len(rows) == 6*len(VARIANTS)
    summary = Counter(r["variant"] for r in rows if r["joint"])
    assert [summary[x] for x in VARIANTS] == [0, 2, 3, 6, 6, 6]
    output(args, "recoveries.csv", rows)
    output(args, "schedules.csv", masks)
    print("Verified six original runs and 36 training replays, joint passes",
          {x: summary[x] for x in VARIANTS})


if __name__ == "__main__":
    main()
