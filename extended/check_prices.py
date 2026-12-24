"""Independent check of the price intervention from comnet. Needs the prepared image features.

The frozen menu generator and physical simulator are shared. This program never
imports pressure.py. It recomputes the policy using probability reweighting and
inverse-CDF draws. Reference controls run under the frozen actor without changes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import experiment as ex
import numpy as np

TARGETS = [7.5, 9., 10.5]
ARMS = ["Feedback", "Fixed2", "Fixed6", "NoDual", "C-FedLAC", "ScoreOnly"]
CONTROLS = {"NoDual", "C-FedLAC"}
LHEAD = ["price_before", "actual_energy", "price_change_extended", "predicted_ratio_drop"]


class Reweighted:
    """Reuse menu construction. Sample p_j exp(-price * upper_j / allowance)."""
    def __init__(self, name, seed, b):
        self.theta = np.zeros(9)
        self.dual = np.zeros(5)
        self.name, self.b, self.critic = name, b, 0.
        self.price = {"Fixed2": 2., "Fixed6": 6.}.get(name, 0.)
        self.log, self.rng = [], self
        self.uniform = np.random.default_rng(seed + 80000)
    choose = ex.Actor.choose

    def choice(self, n, p):
        upper = self.f[:, 6] * 15.
        weight = p if self.name == "ScoreOnly" else p * np.exp(-self.price*upper/self.b)
        self.dist = weight / weight.sum()
        self.reduction = (p @ upper - self.dist @ upper)/self.b
        assert self.reduction >= -1.e-11
        cdf = np.cumsum(self.dist)
        return int(np.searchsorted(cdf, self.uniform.random()*cdf[-1], side="right"))

    def step(self, reward, cost):
        joules = 15. * cost[2]
        gap = joules/self.b - .95
        adjust = self.price*gap if self.name == "ScoreOnly" else 0.
        delta = reward - adjust - self.critic
        self.critic += .12*delta
        if self.active:
            jac = self.f[self.index] - np.sum(self.f*self.dist[:, None], axis=0)
            self.theta += .18*delta*jac
        previous = self.price
        if self.name in ("Feedback", "ScoreOnly"):
            self.price = min(12., max(0., previous+2*gap))
        self.log.append([previous, joules, self.price-previous,
                         self.reduction if self.active else 0.])


def check(job):
    root, ds, seed = job
    base = root / f"{ds}_{seed}"
    rows = json.loads(base.with_suffix(".json").read_text())
    assert len(rows) == 18
    with np.load(base.with_suffix(".npz")) as f:
        trace, ledger = f["trace"], f["ledger"]
        for field, labels in [("targets", TARGETS), ("names", ARMS),
                              ("fields", ex.COLUMNS), ("ledger_fields", LHEAD)]:
            assert f[field].tolist() == labels
    assert trace.shape == (18, 100, 18) and ledger.shape == (18, 100, 4)
    assert np.isfinite(trace).all() and np.isfinite(ledger).all()
    world = ex.sample_world(ds, seed)
    spec = importlib.util.spec_from_file_location("audit_simulator", ex.__file__)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    sim.LAC = tuple(ARMS)
    for j, row in enumerate(rows):
        b, name = TARGETS[j//6], ARMS[j%6]
        tr, lg = trace[j], ledger[j]
        assert (row["method"], row["allowance"]) == (name, b)
        assert hashlib.sha256(tr.tobytes()+lg.tobytes()).hexdigest() == row["trace"]
        if name in CONTROLS and j >= 6:
            assert np.array_equal(tr, trace[j % 6]) and np.array_equal(lg, ledger[j % 6])
            assert row["fingerprint"] == rows[j%6]["fingerprint"]
        elif name in CONTROLS:
            result, replay = ex.run(world, "nominal", name)
            assert np.array_equal(replay, tr)
            dual = 0.
            expected = []
            for energy in tr[:, 7]:
                expected.append([dual, energy, 0., 0.])
                if name == "C-FedLAC":
                    dual = min(1., max(0., dual+.025*(energy/15.-.8)))
            np.testing.assert_allclose(expected, lg, atol=1e-10, rtol=0)
        else:
            actor = Reweighted(name, seed, b)
            sim.Actor = lambda *args: actor
            result, replay = sim.run(world, "nominal", name)
            np.testing.assert_allclose(replay, tr, atol=1e-10, rtol=0)
            np.testing.assert_allclose(actor.log, lg, atol=1e-10, rtol=0)
        if j < 6 or name not in CONTROLS:
            for key, value in result.items():
                assert value == row["nominal" if key == "joint" else key], (base, name, b, key)
        else:
            for key in rows[j % 6]:
                if key not in ("allowance", "excess_j", "joint"):
                    assert row[key] == rows[j % 6][key]
        energy = float(tr[:, 7].mean())
        assert row["joint"] == int(bool(row["nominal"]) and energy <= b+1.e-10)
        np.testing.assert_allclose(
            [row["excess_j"], row["price"], row["predicted_reduction"], row["passes"]],
            [max(0., energy-b), lg[:, 0].mean(), lg[:, 3].mean()*b,
             (tr[:, 1]*tr[:, 2]).mean()], atol=1e-10, rtol=0)
    return ([r["joint"] for r in rows], sum(r["nominal"] for r in rows),
            int(rows[3]["fingerprint"] == rows[4]["fingerprint"]),
            int(np.all(trace[3, :, [2, 16, 17]] == trace[4, :, [2, 16, 17]])))


def calibration(job):
    root, tuned, ds = job
    choices = json.loads((tuned/"choices.json").read_text())[ds]
    spec = importlib.util.spec_from_file_location("audit_simulator", ex.__file__)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    sim.LAC = ("Calibrated",)
    grid = [i/8 for i in range(9)]
    development, tests = list(range(11101, 11105)), list(range(10101, 10113))
    assert set(development).isdisjoint(tests)
    scores = {p: [] for p in grid}
    successes = np.zeros(3, int)
    for seed in development+tests:
        key = f"{ds}_{seed}"
        world = ex.sample_world(ds, seed)
        if seed in development:
            world["xt"], world["yt"] = world["x"][world["val"]], world["y"][world["val"]]
        recorded = json.loads((tuned/(key+".json")).read_text())
        prices = grid if seed in development else sorted(set(choices))
        assert [r["coefficient"] for r in recorded] == prices
        with np.load(tuned/(key+".npz")) as store:
            arr = store["trace"]
            assert len(arr) == len(prices) and store["prices"].tolist() == prices
        for r, tr in zip(recorded, arr):
            p = r["coefficient"]
            actor = Reweighted("Calibrated", seed, 1.)
            actor.price = p
            sim.Actor = lambda *args: actor
            row, replay = sim.run(world, "nominal", "Calibrated")
            np.testing.assert_allclose(tr, replay, atol=1.e-10, rtol=0.)
            assert hashlib.sha256(tr.tobytes()).hexdigest() == r["trace"]
            row.update(coefficient=p, passes=float((tr[:, 1]*tr[:, 2]).mean()))
            assert all(row[k] == v for k, v in r.items() if k != "trace")
            if seed in development:
                assert "accuracy" not in r and "testloss" not in r
                scores[p].append(row)
            else:
                for i, b in enumerate(TARGETS):
                    if choices[i] == p:
                        successes[i] += int(row["joint"] and row["energy"] <= b+1.e-10)
                if p == 0.:
                    with np.load(root/(key+".npz")) as refs:
                        assert np.array_equal(tr, refs["trace"][ARMS.index("NoDual")])
                    ref = json.loads((root/(key+".json")).read_text())[ARMS.index("NoDual")]
                    assert r["fingerprint"] == ref["fingerprint"]
        if seed == development[-1]:
            for b, chosen in zip(TARGETS, choices):
                def priority(p):
                    hits = sum(r["joint"] and r["energy"] <= b+1.e-10 for r in scores[p])
                    return (-hits, -sum(r["goodput"] for r in scores[p]), p)
                assert chosen == min(grid, key=priority)
    return dict(dataset=ds, chosen=choices, joint=successes.tolist(),
                zero_price_identities=len(tests) if 0. in choices else 0,
                reruns=len(development)*len(grid)+len(tests)*len(set(choices)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=Path, default=Path("../price_jobs"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--tuned", type=Path, help="Also rerun calibration and held-out prices")
    args = p.parse_args()
    assert hashlib.sha256(Path(ex.__file__).read_bytes()).hexdigest() == (
        "e616174fa3c8f80beacdf10b67096391650e03be0a2cf2b432c2ff8478f8ba75")
    jobs = [(args.jobs, ds, i) for ds in ("c10", "c100", "tiny") for i in range(10101, 10113)]
    for suffix in (".json", ".npz"):
        assert {f.stem for f in args.jobs.glob("*"+suffix)} == {f"{ds}_{i}" for _, ds, i in jobs}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        passes, nominal, equal_models, equal_actions = zip(*pool.map(check, jobs))
        tuned = []
        if args.tuned:
            more = [(args.jobs, args.tuned, ds) for ds in ("c10", "c100", "tiny")]
            tuned = list(pool.map(calibration, more))
    counts = np.sum(passes, axis=0).reshape(3, 6)
    print(json.dumps(dict(jobs=len(jobs), rows=len(jobs)*18, reruns=len(jobs)*14,
        unchanged_controls=len(jobs)*2, round_replays=len(jobs)*1400,
        repeated_controls=len(jobs)*4, equal_control_models=sum(equal_models),
        equal_control_schedules=sum(equal_actions), nominal_rows=sum(nominal),
        extended_passes=int(counts.sum()), methods=ARMS, targets=TARGETS,
        joint_by_target=counts.tolist(), calibration=tuned, status="PASS"), indent=2))


if __name__ == "__main__":
    main()
