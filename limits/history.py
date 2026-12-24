"""Independent reset-by-reset audit. Run python -B -m limits.history from the root."""
import argparse
from collections import Counter
import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

N, T, D, LIMIT = 50, 100, 8, 120
ROOT = Path("limits")
LTE = ("cnn", "repair", "transfer")
STUDIES = dict(exact="Exact", nominal="Nominal", tight="Tight", shock="Shock",
               matched="Matched", head="Weights only", cnn="LTE",
               repair="LTE, four reserved", transfer="LTE, prices")
KEY = ("study", "dataset", "seed", "method")
HEAD = dict(c10=9600, c100=96000, tiny=192000)
CNN = dict(c10=258536, c100=293456, tiny=332256)
K_VALUES = range(6, 11)
NAMES = ("C-FedLAC", "PPO-L", "UniformMenu", "NoAge", "NoDual")


def arguments(doc):
    if not __debug__:
        raise RuntimeError("Run without -O to enable consistency checks")
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--write", action="store_true", help="Regenerate derived files")
    p.add_argument("--out", type=Path, default=ROOT)
    return p.parse_args()


def output(args, name, data):
    path = args.out / name
    if name.endswith(".csv"):
        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
        data = buf.getvalue()
    if name.endswith(".json"):
        data = json.dumps(data, sort_keys=True, indent=2) + "\n"
    raw = data.encode("utf-8")
    if args.write:
        args.out.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    elif path.read_bytes() != raw:
        raise ValueError("Recomputed data differ for " + str(path))


def keyed(path):
    with open(path, newline="") as src:
        rows = list(csv.DictReader(src))
    table = {tuple(r[c] for c in KEY): r for r in rows}
    assert len(table) == len(rows)
    return table


def histories():
    """Read schedules from the archives, never from the published warning table."""
    for f in sorted(Path("results/traces").glob("*.npz")):
        ds, study = f.stem.split("_")
        if study == "overload":
            continue
        with np.load(f) as archive:
            names, fields = archive["methods"], archive["columns"]
            traces, seeds = archive["values"], archive["seeds"]
        for seed, block in zip(seeds, traces, strict=True):
            for method, rows in zip(names, block, strict=True):
                if (study == "matched" and method != "NoGuard") or (
                        study != "matched" and method in NAMES):
                    yield (study, ds, str(seed), str(method)), dict(zip(fields, rows.T))
    with open("results/head.csv", newline="") as src:
        lookup = {(r["dataset"], r["seed"]): r for r in csv.DictReader(src)
                  if r["method"] == "C-FedLAC"}
    with open("age/masks.csv", newline="") as src:
        for item in csv.DictReader(src):
            ds, seed = item["dataset"], item["seed"]
            record = lookup.pop((ds, seed))
            assert record["trace_sha256"] == item["trace_sha256"]
            # The head mask archive has requests only. The original summary
            # certifies that every requested client returned in all 36 rows.
            assert int(record["hard"]) == 1 and float(record["miss"]) == 0
            bits = np.array(item["masks"].split(), dtype=np.int64)
            assert sum(int(x).bit_count() for x in bits) == round(T*float(record["goodput"]))
            yield ("head", ds, seed, "C-FedLAC"), dict(selected_bits=bits, success_bits=bits)
    assert not lookup
    for study in LTE:
        for f in sorted(Path("extended/results").glob(study + "_*.zip")):
            with ZipFile(f) as archive:
                for file in sorted(archive.namelist()):
                    if not file.endswith(".npz"):
                        continue
                    ds, seed = Path(file).stem.split("_")
                    with np.load(BytesIO(archive.read(file))) as d:
                        fields, names, block = d["fields"], d["names"], d["trace"]
                    for method, rows in zip(names, block, strict=True):
                        yield (study, ds, seed, str(method)), dict(zip(fields, rows.T))


def caps(study, ds):
    size = CNN[ds] if study in LTE else HEAD[ds] if study == "head" else 4351528
    menu = 6 if study in LTE or study == "matched" else 7
    # Bytes and hundredths of one credit, no rounding ambiguity.
    screen = min(10, 37500000 // size - 1, 25 // 3)
    assert menu <= screen
    return size, menu, screen


def decode(values):
    m = values.astype(np.int64)
    assert m.shape == (T,) and np.all((m == values) & (m >= 0) & (m < 2**N))
    return (m[:, None] & (1 << np.arange(N))) != 0


def raw_cost(x):
    return np.maximum(0, x-D).sum(axis=-1)


def best(x, k, remaining):
    """Directly reset the k oldest sorted ages each slot, until horizon or zero tail."""
    assert k >= 6 and np.all(x >= 0)
    a = np.sort(x, axis=-1)
    path = []
    for j in range(1, (N+k-1)//k+1):
        a[..., k:] = a[..., :-k] + 1
        a[..., :k] = 0
        path.append(np.where(j <= remaining, raw_cost(a), 0))
    assert np.all(raw_cost(a) == 0)  # ceil(50/6)-1 <= threshold
    return np.stack(path, axis=-1)


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0])+1 if len(idx) else 0


def per_case(key, trace, prior):
    study, ds, seed, method = key
    size, k, screen = caps(study, ds)
    s, r = (decode(trace[name + "_bits"]) for name in ("selected", "success"))
    assert not (r & ~s).any() and s.sum(1).max() <= k
    # Index t describes the prefix of length t before one-based decision t+1.
    # Include the final state to date a failure caused by the very last action.
    age = np.zeros((T+1, N), dtype=np.int32)
    for t in range(T):
        age[t+1] = (age[t]+1) * ~s[t]
    charge = raw_cost(age)
    if "exposure" in trace:
        np.testing.assert_allclose(charge[1:]/(D*N), trace["exposure"], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(r.sum(1), trace["goodput"])
        np.testing.assert_array_equal((r != s).any(1), trace["miss"])
    assert np.all(charge[1:][s.any(1)] <= LIMIT)
    remain = T-np.arange(T+1)
    path = best(age, k, remain)
    bad = path.max(-1) > LIMIT
    w, immediate = first(bad), first(path[:, 0] > LIMIT)
    idle = int(np.flatnonzero(s.any(1))[-1])+2 if s.any() and not s[-1].any() else 0
    if not s.any():
        idle = 1
    cumulative = np.cumsum(charge) + path.sum(-1)
    assert (np.diff(cumulative) >= 0).all()
    # Cross-check after computing the dates independently.
    assert int(prior["k"]) == k and int(prior["first_warning"]) == w
    assert int(prior["first_immediate"]) == immediate
    assert int(prior["first_terminal_idle"]) == idle
    assert int(prior["first_mean_failure"]) == first(cumulative[:-1] > T*LIMIT)
    assert int(prior["actual_age_sum"]) == cumulative[-1]
    if not w:
        return None
    pos = w-1
    assert pos > 0 and idle and w <= immediate and int(prior["best_at_warning"]) == cumulative[pos]
    # Keep the observed state and remaining duration fixed for every k.
    peaks = {m: int(best(age[pos], m, remain[pos]).max()) for m in K_VALUES}
    assert peaks[k] > LIMIT and all(peaks[m] >= peaks[m+1] for m in range(6, 10))
    # Check age feasibility of a different ranking in the preceding decision
    # at exactly the same cardinality, relaxing all physical restrictions.
    last_count = int(s[pos-1].sum())
    alternative = np.sort(age[pos-1])+1
    if last_count:
        alternative[-last_count:] = 0
    same_size = max(int(raw_cost(alternative)), int(best(alternative, k, remain[pos]).max())) <= LIMIT
    assert not same_size or last_count
    delivered = np.r_[0, np.cumsum(r.sum(1))]
    failures = np.r_[0, np.cumsum((s != r).any(1))]
    impossible_floor = delivered + k*remain < 500
    failure_age = cumulative > T*LIMIT
    lost = (failures > 0) | impossible_floor | failure_age
    assert np.all(lost[1:] >= lost[:-1])
    # Necessary service checks only. They cannot certify a physically feasible path.
    gap = max(0, 500-int(delivered[pos]))
    prepaid = int(s[:pos].sum() + s[:pos].any(1).sum())
    assert size*(prepaid + gap + (gap+k-1)//k) <= 37500000*T
    assert 3*(delivered[pos] + gap) <= 25*T
    assert not failure_age[pos]
    date = first(lost)
    return dict(zip(KEY, key), k=k, screen_k=screen, size_bytes=size, warning=w,
                first_immediate=immediate, first_final_idle=idle,
                timing="early" if w < idle else "same" if w == idle else "late",
                previous_requests=last_count, same_size_preserves_age=int(same_size),
                **{f"peak_{m}": peaks[m] for m in K_VALUES},
                blocked_screen=int(peaks[screen] > LIMIT),
                blocked_10=int(peaks[10] > LIMIT),
                min_mean_numerator=int(cumulative[pos]), prefix_returns=int(delivered[pos]),
                prefix_failed_rounds=int(failures[pos]), prior_miss=int(failures[pos] > 0),
                floor_lost=int(impossible_floor[pos]),
                floor_lost_10=int(delivered[pos]+10*remain[pos] < 500),
                open_at_warning=int(not lost[pos]), first_mean_lost=first(failure_age),
                first_floor_lost=first(impossible_floor), first_miss_lost=first(failures > 0),
                first_lost=date, open_slots=max(0, (date or T+1)-w))


def counts(rows):
    c = Counter(warned=len(rows))
    for row in rows:
        for field in ("blocked_screen", "blocked_10", "prior_miss", "floor_lost",
                      "floor_lost_10", "open_at_warning", "same_size_preserves_age"):
            c[field] += row[field]
        for k in range(6, 10):
            c[f"blocked_{k}"] += int(row[f"peak_{k}"] > LIMIT)
        c[row["timing"]] += 1
        c["previous_dispatch"] += int(row["previous_requests"] > 0)
        c["miss_and_floor"] += row["prior_miss"]*row["floor_lost"]
        c["open_same_size"] += row["same_size_preserves_age"]*row["open_at_warning"]
    if rows:
        c["max_age_mean"] = max(r["min_mean_numerator"] for r in rows)/(T*D*N)
        times = [r["open_slots"] for r in rows if r["open_at_warning"]]
        if times:
            c["open_slots_median"] = float(np.median(times))
            c["open_slots_range"] = [min(times), max(times)]
    return dict(c)


def main():
    args = arguments(__doc__)
    audit = keyed("age/events.csv")
    rows = []
    for key, trace in histories():
        row = per_case(key, trace, audit.pop(key))
        if row:
            rows.append(row)
    assert not audit and len(rows) == 416
    assert sum(r["open_at_warning"] for r in rows) == 325
    summary = {"total": counts(rows)}
    for field in ("study", "k", "timing", "open_at_warning"):
        for val in sorted({r[field] for r in rows}):
            summary[f"{field}={val}"] = counts([r for r in rows if r[field] == val])
    lines = []
    for study, title in [*STUDIES.items(), ("total", "All")]:
        c = summary["study="+study if study != "total" else study]
        if study == "total":
            lines.append(r"\midrule")
        values = ("warned", "blocked_8", "blocked_screen", "blocked_10", "prior_miss",
                  "floor_lost", "open_at_warning", "same_size_preserves_age")
        lines.append(" & ".join([title]+[str(c[v]) for v in values])+r" \\")
    output(args, "warnings.csv", rows)
    output(args, "history.json", summary)
    output(args, "history.tex", "\n".join(lines)+"\n")
    print("Checked 2,088 histories", summary["total"])


if __name__ == "__main__":
    main()
