"""Service-only suffixes conditional on recorded histories, using local LTE inputs."""
import csv
from functools import lru_cache
from limits.history import (N, T, LIMIT, KEY, LTE, raw_cost, np, keyed, arguments,
                            output, histories, decode, caps)
from audit import radio
from extended.radio import CACHE, rates


@lru_cache(maxsize=72)
def resources(seed, study):
    rate, cpu, tx, work, battery, error, cohort = radio(int(seed), study, T)
    forecast = rate
    if study in LTE:
        rate = rates(int(seed))/1e6
        forecast = np.vstack([np.full((1, N), 4.), rate[:-1]])
    return rate, forecast, cpu, tx, work, battery, error, cohort


def mask(ids):
    return sum(1 << int(i) for i in ids)


def simulate(key, record, obs, orders, rule):
    study, ds, seed, method = key
    w = int(record["warning"])
    first = w-1 if rule == "preceding" else w
    size, k, _ = caps(study, ds)
    packet = size/1e6
    is_lte = study in LTE
    deadline = 3. if is_lte else 8. if study == "tight" else 12.
    fixed = .34188+packet/5
    rate, pred, cpu, tx, work, initial, error, cohort = resources(seed, study)
    battery = initial.copy()
    sent, received = decode(obs["selected_bits"]), decode(obs["success_bits"])
    age = np.zeros(N, dtype=np.int64)
    residuals, costs, path = [], [], []
    old_steps = obs.get("epochs", np.ones(T, dtype=int))
    for t in range(T):
        if study == "shock" and t == 30:
            battery[cohort] *= .25
        q = 1. if study == "exact" else 1.15
        if study == "shock" and residuals:
            q = max(q, float(np.quantile(residuals[-100:], .95)))
        if t+1 <= first and not is_lte and study != "head":
            assert abs(q - obs["margin"][t]) < 1e-10
        before = t+1 < first
        if before:
            ids = orders[t] if study == "shock" else np.flatnonzero(sent[t])
            assert mask(ids) == obs["selected_bits"][t]
            e = int(old_steps[t])
        else:
            pool = np.flatnonzero(battery >= .5)
            order = pool[np.argsort(-age[pool], kind="stable")]
            ids = np.empty(0, dtype=int)
            e = 1
            sizes = (6,) if k == 6 else (7, 6, 5)
            if rule == "preceding" and t+1 == first and sent[t].any():
                # One re-ranking at identical work. Defer on failure.
                sizes = (int(sent[t].sum()),)
                e = int(old_steps[t])
            for m in sizes:
                if len(order) < m:
                    continue
                s = order[:m]
                if rule != "mean" and raw_cost(age+1)-raw_cost(age[s]+1) > LIMIT:
                    continue
                air = (8*packet/pred[t, s]).sum()/10
                c = e*cpu[t, s]
                upper = .08 + q*(tx[s]*air + work[s]*c)
                if (fixed + q*(air+c.max()) <= deadline and np.all(upper <= battery[s])
                        and upper.sum() <= 15 and (m+1)*packet <= 37.5 and .03*m <= .25):
                    ids = s
                    break
        assert np.all(battery[ids] >= .5) and len(set(ids)) == len(ids)
        air = (8*packet/pred[t, ids]).sum()/10
        # The current LTE observation enters only after choosing the set and shares.
        if is_lte:
            upload = air*pred[t, ids]/rate[t, ids]
            computation = cpu[t, ids]*e
        else:
            upload = air*error[t, ids]
            computation = cpu[t, ids]*e*error[t, ids]
            if study == "shock":
                residuals.extend(error[t, ids].tolist())
        duration = fixed+upload+computation
        demand = .08 + tx[ids]*upload + work[ids]*computation
        actual = ids[(duration <= deadline) & (demand <= battery[ids])]
        spent = np.minimum(demand, battery[ids])
        battery[ids] -= spent
        age += 1
        age[ids] = 0
        m = len(ids)
        c = [(m+int(m>0))*packet, max(0., duration.max(initial=0.)/deadline-1.),
             float(spent.sum()), int(raw_cost(age))/400, .03*len(actual)]
        if before:
            assert mask(actual) == obs["success_bits"][t]
            for j, field in enumerate(("traffic", "excess", "energy", "exposure", "credit")):
                assert abs(obs[field][t]-c[j]) < 1e-9
        costs.append(c)
        path.append((mask(ids), mask(actual), e))
    costs = np.asarray(costs)
    requests = [a.bit_count() for a,b,e in path]
    returns = sum(b.bit_count() for a,b,e in path)
    misses = sum(a != b for a,b,e in path)
    mean = costs.mean(0)
    five = int(np.all(mean <= np.array([37.5, .04, 15., .30, .25])+1e-10))
    joint = int(five and not misses and returns >= 500)
    if joint:
        assert int(record["open_at_warning"]) or rule == "preceding"
    if rule == "mean" and study == "head":
        assert returns == int(record["prefix_returns"])+623 and joint
    label = dict(zip(KEY, key), rule=rule, first=first)
    row = dict(**label, first_requests=requests[first-1], joint=joint, five=five,
               floor=int(returns >= 500), age_pass=int(mean[3] <= .3+1e-10),
               hard=int(misses == 0), missed_rounds=misses, returns=returns,
               max_age=float(costs[:, 3].max()), idle=requests.count(0),
               age_excess=int((costs[:, 3] > .3+1e-10).sum()),
               **dict(zip(("traffic", "excess", "energy", "age", "credit"), map(float, mean))))
    # All suffix steps equal one, except a possible repeated round for 'preceding'.
    suffix = path[first-1:]
    assert all(e == 1 for a,b,e in suffix[1:])
    plan = dict(**label, first_steps=suffix[0][2],
                sent=" ".join(str(a) for a,b,e in suffix),
                failed=" ".join(f"{j}:{a^b}" for j,(a,b,e) in enumerate(suffix, first) if a != b))
    return row, plan


def main():
    args = arguments(__doc__)
    if not CACHE.is_file():
        raise FileNotFoundError("Provide the pinned LTE ZIP via CFLAC_RADIO. No download attempted.")
    warnings = keyed("limits/warnings.csv")
    order = keyed("limits/shock_order.csv")
    with open("age/recovery_rounds.csv", newline="") as src:
        heads = list(csv.DictReader(src))
    cases, plans = [], []
    for key, obs in histories():
        if key not in warnings:
            continue
        study, ds, seed, method = key
        alert = warnings.pop(key)
        orders = []
        if study == "shock":
            orders = [np.array(item.split(), dtype=int)
                      for item in order.pop(key)["orders"].split("|")]
            assert len(orders) == int(alert["warning"])-1
        if study == "head":
            # Exactly the first 11 rows match the original trajectory in the head replay.
            prefix = [r for r in heads if r["dataset"] == ds and r["seed"] == seed][:11]
            assert len(prefix) == int(alert["warning"])-1
            for field in ("epochs", "traffic", "excess", "energy", "exposure", "credit"):
                obs[field] = np.array([float(r[field]) for r in prefix])
            for field in ("selected_bits", "success_bits"):
                np.testing.assert_array_equal(obs[field][:11], [int(r[field]) for r in prefix])
        for rule in ("strict", "mean", "preceding"):
            row, plan = simulate(key, alert, obs, orders, rule)
            cases.append(row)
            plans.append(plan)
    assert not warnings and not order and len(cases) == 3*416
    output(args, "service.csv", cases)
    output(args, "suffixes.csv", plans)
    print("Replayed all warnings, joint passes", {r: sum(x["joint"] for x in cases if x["rule"] == r)
                                                 for r in ("strict", "mean", "preceding")})


if __name__ == "__main__":
    main()
