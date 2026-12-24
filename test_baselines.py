"""Run with python -m unittest test_baselines from the experiment directory."""
import unittest
import numpy as np
from baselines import Baseline, _Network, _categorical, _policy_derivative


class SelectorChecks(unittest.TestCase):
    def test_masked_gradient(self):
        rng = np.random.default_rng(3024)
        x = rng.normal(size=(5, 6))
        net = _Network(rng, 6, 4)
        logits, memo = net.forward(x)
        mask = np.array([[1, 1, 0, 0], [1, 0, 1, 1], [1, 0, 1, 1],
                         [0, 1, 1, 1], [1, 1, 1, 0]], dtype=bool)
        a = np.array([1, 3, 2, 1, 0])
        p = _categorical(logits, mask)
        old = p[np.arange(5), a] / np.array([1.05, 1.23, .72, 1., .82])
        adv = np.array([.4, .2, -.4, .5, -1.])
        def loss():
            z = _categorical(net.forward(x)[0], mask)
            ratio = z[np.arange(5), a] / old
            surrogate = np.minimum(adv*ratio, adv*np.clip(ratio, .8, 1.2))
            return np.mean(-surrogate + .01*(z*np.log(np.maximum(z, 1e-300))).sum(1))
        gradient = net.backward(memo, _policy_derivative(p, a, old, adv))
        for layer, g in zip(net.params, gradient):
            d = rng.normal(size=layer.shape)
            d /= np.linalg.norm(d)
            eps = 1e-5
            layer += eps*d
            hi = loss()
            layer -= 2*eps*d
            lo = loss()
            layer += eps*d
            np.testing.assert_allclose((hi-lo)/(2*eps), (g*d).sum(), rtol=1e-6, atol=1e-10)

    def test_empty_rounds_replay_and_updates(self):
        n, k = 50, 7
        def simulate(name):
            rng = np.random.default_rng(6000)
            model = Baseline(name, n, k, 6000)
            count, loss = np.zeros(n), np.ones(n)
            trace = []
            for t in range(100):
                avail = rng.random(n) < (.8 if t else 0.)
                obs = dict(loss=loss.copy(), size=np.ones(n), delay=rng.uniform(1., 2., n),
                           energy=rng.uniform(.5, 2., n), count=count.copy(), available=avail,
                           deadline=2., budget=15., t=t)
                scores = model.score(obs)
                self.assertEqual(scores.shape, (n,))
                self.assertFalse(np.isnan(scores).any())
                self.assertTrue(np.isneginf(scores[~avail]).all())
                chosen = np.zeros(n, bool)
                chosen[np.argsort(-scores)[:min(np.isfinite(scores).sum(), k)]] = True
                success = chosen & (rng.random(n) < .9)
                count += success
                loss[success] *= .98
                obs.update(post_loss=loss.copy(), global_acc=.2+t*.004, local_acc=rng.random(n),
                           spent=chosen*obs['energy'], actual_delay=chosen*obs['delay'])
                model.feedback(chosen, success, 0., obs)
                trace.append(scores)
            if name == 'FedPPO':
                for net in (model.ppo.actor, model.ppo.critic):
                    self.assertEqual(net.t, 100)
                    self.assertTrue(all(np.isfinite(v).all() for v in net.params))
                    self.assertGreater(np.linalg.norm(net.m[0]), 0.)
            self.assertGreater(count.sum(), 0)
            return np.array(trace)
        for name in ('FedPPO', 'Hu', 'ELCS', 'Hermes'):
            with self.subTest(name=name):
                np.testing.assert_array_equal(simulate(name), simulate(name))


if __name__ == '__main__':
    unittest.main()
