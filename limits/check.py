"""Read archived offline witnesses as inputs and independently check their feasibility."""
from collections import defaultdict
import csv
from limits.history import T, N, KEY, np, keyed, histories, decode, caps
from audit import radio


def records(path):
    with open("limits/"+path, newline="") as f:
        yield from csv.DictReader(f)


def check(key, obs, alert, row, suffix):
    study, ds, seed, method = key
    assert study in ("shock", "tight", "matched")
    p, k, _ = caps(study, ds)
    p /= 1e6
    offset = int(alert["warning"])-1
    assert int(row["start"]) == offset+1
    assert len(suffix) == T-offset
    rate, cpu, tx, work, initial, factors, cohort = radio(int(seed), study, T)
    used = decode(obs["selected_bits"])
    np.testing.assert_array_equal(obs["success_bits"][:offset], obs["selected_bits"][:offset])
    used[offset:] = False
    # Recover prefix shares from the equal-time rule, then read the proposed
    # suffix from disk without invoking the planner or its lower-bound formula.
    x = used/rate
    x /= np.where(x.sum(-1, keepdims=True) > 0, x.sum(-1, keepdims=True), 1.)/10
    for t, record in enumerate(suffix, offset):
        assert int(record["slot"]) == t+1
        ids = list(map(int, record["clients"].split()))
        shares = list(map(float, record["shares"].split()))
        assert len(set(ids)) == len(ids) == len(shares)
        assert all(0 <= i < N for i in ids)
        assert all(v > 0 for v in shares) and sum(shares) <= 10.
        used[t, ids] = True
        x[t, ids] = shares
    assert np.array_equal(x > 0., used)
    assert np.all(x.sum(1) <= 10.+1e-10) and np.all(x[offset:].sum(1) <= 10.)
    steps = np.ones((T, 1))
    steps[:offset, 0] = obs["epochs"][:offset]
    counts = used.sum(1)
    assert np.all((counts == 0) | ((counts >= (6 if k == 6 else 5)) & (counts <= k)))
    elapsed = steps*cpu*factors
    airtime = 8*p*factors/(rate*np.where(used, x, 1.))
    delays = (.34188+p/5+elapsed+airtime)*used
    demand = (.08+elapsed*work+airtime*tx)*used
    prior = np.cumsum(demand, axis=0)-demand
    available = initial-prior
    if study == "shock":
        available[30:, cohort] -= .75*(initial[cohort]-prior[30, cohort])
    assert np.all(available[used] >= .5) and np.all(available >= demand)
    assert np.max(delays) <= (8 if study == "tight" else 12)
    assert np.max(demand.sum(1)) <= 15.
    np.testing.assert_allclose(demand.sum(1)[:offset], obs["energy"][:offset], rtol=0, atol=1e-9)
    ticks = np.arange(1, T+1)[:, None]
    ages = ticks-np.maximum.accumulate(ticks*used, axis=0)
    stats = dict(traffic=p*(counts+(counts>0)).mean(), energy=demand.sum()/T,
                 age=np.maximum(0, ages-8).mean()/8, credit=.03*counts.mean(),
                 peak_j=demand.sum(1).max(), min_battery=(available-demand).min())
    assert stats["traffic"] <= 37.5 and stats["energy"] <= 15.
    assert stats["age"] <= .3 and stats["credit"] <= .25
    assert counts.sum() == int(row["returns"]) >= 500 and int(row["joint"])
    assert all(abs(v-float(row[c])) <= 1e-9 for c, v in stats.items())


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    alerts = keyed("limits/warnings.csv")
    success = {tuple(r[c] for c in KEY) for r in records("service.csv")
               if r["rule"] == "mean" and int(r["joint"])}
    missed = {key for key, r in alerts.items() if int(r["prior_miss"])}
    offline = keyed("limits/offline.csv")
    assert (len(success), len(missed), len(offline)) == (294, 91, 31)
    assert len(missed | success | set(offline)) == len(alerts) == 416
    assert missed | success | set(offline) == set(alerts)
    plans = defaultdict(list)
    for r in records("allocations.csv"):
        plans[tuple(r[c] for c in KEY)].append(r)
    assert set(plans) == set(offline)
    for key, obs in histories():
        if key in offline:
            check(key, obs, alerts[key], offline.pop(key), plans.pop(key))
    assert not offline and not plans
    print("Verified all 31 allocation witnesses and the partition of 416 warnings.")


if __name__ == "__main__":
    main()
