"""Check suffix schedules and report contract outcomes without external inputs."""
import csv
from collections import Counter
from limits.history import (KEY, T, D, N, STUDIES, np, keyed, arguments, output, histories,
                            decode, raw_cost)


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    result = {tuple(r[c] for c in (*KEY, "rule")): r for r in rows}
    assert len(rows) == len(result) == 1248
    return result


def verify(r, path, w, trace):
    first = int(path["first"])
    assert first == int(r["first"]) == int(w["warning"]) - int(r["rule"] == "preceding")
    sent = np.array(trace["selected_bits"], dtype=np.int64)
    got = np.array(trace["success_bits"], dtype=np.int64)
    sent[first-1:] = np.array(path["sent"].split(), dtype=np.int64)
    got[first-1:] = sent[first-1:]
    for pair in path["failed"].split():
        t, bits = map(int, pair.split(":"))
        assert first <= t <= T
        got[t-1] ^= bits
    m, success = decode(sent), decode(got)
    assert np.all(~success | m) and m.sum(-1).max() <= int(w["k"])
    assert m[first-1].sum() == int(r["first_requests"])
    steps = np.arange(1, T+1)[:, None]
    ages = steps-np.maximum.accumulate(steps*m, axis=0)
    age = raw_cost(ages)/(N*D)
    miss = int((sent != got).sum())
    returns = int(success.sum())
    checks = dict(missed_rounds=miss, returns=returns, hard=int(not miss),
                  floor=int(returns >= 500), age_pass=int(age.mean() <= .30+1e-10),
                  age_excess=int((age>.30+1e-10).sum()), idle=int((sent == 0).sum()))
    assert all(int(r[k]) == v for k, v in checks.items())
    if r["rule"] != "mean":
        assert np.all(age[sent > 0] <= .30+1e-10)
    traffic = (m.sum() + (sent > 0).sum())*int(w["size_bytes"])/1e6/T
    assert abs(traffic-float(r["traffic"])) < 1e-9
    assert abs(.03*returns/T-float(r["credit"])) < 1e-9
    assert abs(age.mean()-float(r["age"])) < 1e-9 and abs(age.max()-float(r["max_age"])) < 1e-9
    # Energy and excess here use the recorded replay. limits.service recomputes both.
    five = int(traffic <= 37.5 and float(r["excess"]) <= .04+1e-10
               and float(r["energy"]) <= 15+1e-10 and .03*returns/T <= .25 and checks["age_pass"])
    assert five == int(r["five"])
    assert int(r["joint"]) == int(five and not miss and returns >= 500)


def grouped(rows):
    results = {}
    for rule in ("strict", "mean", "preceding"):
        subset = [r for r in rows if r["rule"] == rule]
        c = Counter(histories=len(subset))
        for key in ("joint", "hard", "floor", "age_pass", "five"):
            c[key] = sum(int(r[key]) for r in subset)
        c["switched_nonempty"] = sum(int(r["first_requests"]) > 0 for r in subset)
        c["joint_strict_age"] = sum(int(r["joint"]) and int(r["age_excess"]) == 0 for r in subset)
        c["open_without_joint"] = sum(int(r["open"]) and not int(r["joint"]) for r in subset)
        c["new_miss_open"] = sum(int(r["open"]) and not int(r["hard"]) for r in subset)
        c["floor_fail_open"] = sum(int(r["open"]) and not int(r["floor"]) for r in subset)
        c["age_fail_open"] = sum(int(r["open"]) and not int(r["age_pass"]) for r in subset)
        results[rule] = dict(c)
    return results


def main():
    args = arguments(__doc__)
    warnings = keyed("limits/warnings.csv")
    results = read("limits/service.csv")
    paths = read("limits/suffixes.csv")
    rows = []
    for key, trace in histories():
        if key not in warnings:
            continue
        w = warnings.pop(key)
        for rule in ("strict", "mean", "preceding"):
            r = results.pop((*key, rule))
            verify(r, paths.pop((*key, rule)), w, trace)
            rows.append(dict(r, open=w["open_at_warning"], timing=w["timing"]))
    assert not paths and not warnings and not results
    summary = {"all": grouped(rows)}
    for field in ("study", "timing", "open"):
        for name in sorted({r[field] for r in rows}):
            summary[field+"="+name] = grouped([r for r in rows if r[field] == name])
    output(args, "witnesses.json", summary)
    lines = []
    for code, title in [*STUDIES.items(), ("all", "All")]:
        stats = summary["study="+code if code != "all" else code]
        if code == "all":
            lines.append(r"\midrule")
        fields = [stats["mean"]["histories"], stats["strict"]["joint"]]
        fields.extend(stats["mean"][x] for x in ("age_pass", "floor", "hard", "joint"))
        fields.extend(stats["preceding"][x] for x in ("joint", "joint_strict_age"))
        lines.append(" & ".join([title]+list(map(str, fields)))+r" \\")
    output(args, "witnesses.tex", "\n".join(lines)+"\n")
    print("Checked all 1,248 service replays", summary["all"])


if __name__ == "__main__":
    main()
