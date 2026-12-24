"""Post-protocol packet-size sensitivity. Run from the experiment directory.

python head.py --workers 2
python head.py --workers 2 --verify

The second command recomputes every nominal trajectory and compares the CSV,
including SHA-256 of both the trained model and the full per-round trace.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import experiment as ex  # sets the same single-threaded BLAS environment
import numpy as np


def check_frozen():
    for line in Path("frozen.sha256").read_text().splitlines():
        digest, filename = line.split()
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen experiment file differs: {filename}")


def head_run(job):
    ds, seed = job
    world = ex.sample_world(ds, seed)
    assert world["x"].shape[1] == 240
    payload = 240*world["c"]*np.dtype("float32").itemsize / 1e6
    original = ex.P, ex.CTRL
    rows = []
    try:
        ex.P = payload
        ex.CTRL = .34188 + 8*ex.P/40
        for method in ex.CFG["methods"]:
            row, trace = ex.run(world, "nominal", method)
            expected = (trace[:, 1] + (trace[:, 1] > 0)) * payload
            np.testing.assert_allclose(trace[:, 5], expected, atol=1e-12, rtol=0)
            row.update(head_MB=payload, control_seconds=ex.CTRL,
                       trace_sha256=hashlib.sha256(trace.astype("<f8", copy=False).tobytes()).hexdigest())
            rows.append(row)
    finally:
        ex.P, ex.CTRL = original
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("results/head.csv"))
    parser.add_argument("--verify", action="store_true", help="Require byte-identical output without replacing it")
    args = parser.parse_args()
    check_frozen()
    jobs = [(ds, seed) for ds in ex.CFG["datasets"] for seed in ex.CFG["seeds"]]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, group in enumerate(pool.map(head_run, jobs), 1):
            rows.extend(group)
            print(i, len(jobs), group[0]["dataset"], group[0]["seed"], flush=True)
    assert len(rows) == len(jobs)*len(ex.CFG["methods"])
    assert len({(r["dataset"],r["seed"],r["method"]) for r in rows}) == len(rows)
    check_frozen()
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = buf.getvalue().encode("utf-8")
    if args.verify:
        if raw != args.out.read_bytes():
            raise ValueError("Recomputed rows, models or round-level traces differ")
        print("Verified every row, model and trace.")
    else:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_bytes(raw)
    print(args.out, len(rows), "rows", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
