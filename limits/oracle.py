"""Offline schedule witnesses on unresolved histories. The current error is known here."""
import csv
from audit import radio
from limits.history import T, N, KEY, raw_cost, np, keyed, arguments, output, histories, decode, caps


def evaluate(key, w, trace):
    study, ds, seed, method = key
    packet, k, _ = caps(study, ds)
    packet /= 1e6
    start = int(w["warning"])-1
    deadline = 8 if study == "tight" else 12
    fixed = .34188+packet/5
    rate, cpu, tx, power, battery, factors, cohort = radio(int(seed), study, T)
    age = np.zeros(N, dtype=int)
    selected = decode(trace["selected_bits"])
    assert np.all(trace["success_bits"][:start] == trace["selected_bits"][:start])
    costs, suffix = [], []
    count = 0
    for t in range(T):
        if study == "shock" and t == 30:
            battery[cohort] *= .25
        s = 8*packet/rate[t]
        xi = factors[t]
        if t < start:
            ids = np.flatnonzero(selected[t])
            e = int(trace["epochs"][t])
            x = 10*s[ids]/s[ids].sum() if len(ids) else np.zeros(0)
        else:
            e = 1
            # Check a client's minimum deadline and battery shares at the
            # realised multiplier. This information is unavailable online.
            spare_time = (deadline-fixed)/xi-cpu[t]
            spare_j = ((battery-.08)/xi-power*cpu[t])/tx
            allowed = np.minimum(spare_time, spare_j)
            lower = s/np.where(allowed > 0, allowed, 1.)
            pool = np.flatnonzero((battery >= .5) & (allowed > 0))
            chosen = []
            free = 10.-1e-7
            for i in pool[np.lexsort((pool, lower[pool], -age[pool]))]:
                if lower[i] < free-1e-9:
                    chosen.append(i)
                    free -= lower[i]
                    if len(chosen) == k:
                        break
            ids = np.array(chosen, dtype=int)
            if len(ids) < (6 if k == 6 else 5):
                ids = ids[:0]
            # Use an equal increment above individual minima, leaving 1e-7 MHz
            # unused to avoid claiming the budget on the wrong side of roundoff.
            # Back off by one client until realised energy fits 15 J.
            while len(ids):
                x = lower[ids]+(10.-1e-7-lower[ids].sum())/len(ids)
                demand = .08+xi[ids]*(power[ids]*cpu[t, ids]+tx[ids]*s[ids]/x)
                if demand.sum() <= 15.:
                    break
                ids = ids[:-1]
                if len(ids) < (6 if k == 6 else 5):
                    ids = ids[:0]
            if not len(ids):
                x = np.zeros(0)
            suffix.append(dict(zip(KEY, key), slot=t+1,
                               clients=" ".join(str(i) for i in ids),
                               shares=" ".join(str(float(z)) for z in x)))
        assert np.all(x > 0.) and x.sum() <= 10+1e-10 and len(ids) <= k
        assert np.all(battery[ids] >= .5)
        dur = fixed+xi[ids]*(cpu[t, ids]*e+s[ids]/x)
        joules = .08+xi[ids]*(power[ids]*cpu[t, ids]*e+tx[ids]*s[ids]/x)
        assert np.all(dur <= deadline) and np.all(joules <= battery[ids])
        battery[ids] -= joules
        age += 1
        age[ids] = 0
        m = len(ids)
        count += m
        charge = ((m+int(m>0))*packet, joules.sum(), raw_cost(age)/400, .03*m)
        if t < start:
            for v, field in zip(charge, ("traffic", "energy", "exposure", "credit")):
                assert abs(trace[field][t]-v) < 1e-9
        costs.append(charge)
    means = np.mean(costs, axis=0)
    return dict(zip(KEY, key), start=start+1, returns=count,
                joint=int(count >= 500 and np.all(means <= [37.5, 15, .30, .25])),
                traffic=means[0], energy=means[1], age=means[2], credit=means[3],
                peak_j=np.max(costs, axis=0)[1], min_battery=battery.min()), suffix


def main():
    args = arguments(__doc__)
    warnings = keyed("limits/warnings.csv")
    with open("limits/service.csv", newline="") as f:
        misses = {tuple(r[c] for c in KEY) for r in csv.DictReader(f)
                  if r["rule"] == "mean" and r["joint"] == "0"}
    pending = {key for key in misses if warnings[key]["open_at_warning"] == "1"}
    assert len(pending) == 31
    results, plans = [], []
    for key, trace in histories():
        if key not in pending:
            continue
        pending.remove(key)
        row, suffix = evaluate(key, warnings[key], trace)
        results.append(row)
        plans.extend(suffix)
    assert not pending and all(r["joint"] for r in results)
    print("Offline successes", sum(r["joint"] for r in results), "of", len(results))
    output(args, "offline.csv", results)
    output(args, "allocations.csv", plans)


if __name__ == "__main__":
    main()
