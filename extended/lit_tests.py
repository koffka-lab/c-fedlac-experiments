"""Check Hu's conditional equations, allocation and paper-specific experiment."""
import csv
import itertools
import math
from pathlib import Path
import unittest
import numpy as np
if __package__:
    from .lit import History, prune, HuStream
    from .lit_resource import minimum_share, solve_p3, ROUNDS, SEEDS, POLICIES
else:
    from lit import History, prune, HuStream
    from lit_resource import minimum_share, solve_p3, ROUNDS, SEEDS, POLICIES


class HuTests(unittest.TestCase):
    def test_history(self):
        h = History()
        feasible = np.array([True, True, False])
        v = h.update([[4,0], [0,2], [2,2]], feasible)
        np.testing.assert_allclose(v, [4/3, 2/3, 4/3])
        h.record([0])
        v = h.update([[4,0], [0,4], [2,2]], feasible)
        np.testing.assert_allclose(v, [1,3,2])
        h.record([1])
        np.testing.assert_array_equal(h.used, [[4,0], [0,6], [0,0]])
        agent = HuStream(3, 2, 11)
        agent.stats = h
        agent.feedback([1,0,1], [0,0,0], 0, dict(spent=np.array([1.,3.,.1]),budget=1.5))
        np.testing.assert_allclose(agent.q, [.5,0.,0.])
    
    def test_minimum_share_and_pruning(self):
        rng = np.random.default_rng(28921)
        for _ in range(128):
            a = 10**rng.uniform(-3.,2.)
            x = rng.uniform(.01,1.)
            self.assertAlmostEqual(minimum_share(a, x * math.log2(1+a/x)), x, places=9)
            self.assertTrue(math.isinf(minimum_share(a, math.log2(1+a)+.01)))
            shares = rng.uniform(.01,.8,6)
            selected = prune(np.arange(6), shares)
            exhaustive = max(k for k in range(7) if any(sum(sub)<=1. for sub in
                                                           itertools.combinations(shares,k)))
            self.assertEqual(len(selected), exhaustive)
            self.assertLessEqual(shares[selected].sum(), 1.)

    def test_p3(self):
        # Direct objective evaluations on a 5,151-point grid in the simplex.
        grid = np.array([(i,j,100-i-j) for i in range(101) for j in range(101-i)]) / 100.
        rng = np.random.default_rng(3680)
        for _ in range(64):
            lower = rng.uniform(.001,.25,3)
            channel = 10.**rng.uniform(-2,1,3)
            weights = rng.uniform(0.,5.,3)
            rho, gap = solve_p3(lower, channel, weights)
            self.assertAlmostEqual(rho.sum(), 1., places=10)
            self.assertTrue(np.all(rho >= lower-1.e-12))
            self.assertLessEqual(gap, 1.e-8)
            candidates = lower + (1.-lower.sum()) * grid
            trial = np.sum(weights / (candidates * np.log1p(channel/candidates)), axis=1)
            actual = np.sum(weights / (rho * np.log1p(channel/rho)))
            self.assertLessEqual(actual, trial.min()*(1+1e-8))

    def test_round_audit(self):
        folder = Path(__file__).resolve().parent
        with (folder / 'lit_rounds.csv').open() as f:
            steps = list(csv.DictReader(f))
        with (folder / 'lit_runs.csv').open() as f:
            run = list(csv.DictReader(f))
        self.assertEqual(len(run), len(SEEDS)*len(POLICIES))
        self.assertEqual(len(steps), ROUNDS*len(run))
        keys = [(int(r['seed']),r['policy']) for r in run]
        self.assertCountEqual(keys, itertools.product(SEEDS, POLICIES))
        for r in run:
            sub = [x for x in steps if (r['seed'],r['policy']) == (x['seed'],x['policy'])]
            self.assertEqual(list(range(1,ROUNDS+1)), [int(x['step']) for x in sub])
            for x in sub:
                m = int(x['delivered'])
                self.assertEqual(m & ~int(x['scheduled']),0)
                self.assertEqual(m.bit_count(),int(x['received']))
                self.assertEqual(int(x['scheduled']).bit_count(),3)
            self.assertEqual(sum(int(x['received']) for x in sub),int(r['delivered']))
            self.assertAlmostEqual(sum(float(x['joules']) for x in sub)/ROUNDS,
                                   float(r['joules_per_round']),places=10)


if __name__ == "__main__":
    unittest.main()
