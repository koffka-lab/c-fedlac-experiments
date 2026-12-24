"""Deterministic selector integration checks. Requires pinned CPU packages and sources."""
from random import Random
from types import SimpleNamespace
import unittest
import numpy as np
import torch

from extended.native import Native, _source, fedcs_order


N, K, SEED = 50, 6, 7101


def observation(t):
    rng = np.random.default_rng(SEED + t)
    return dict(
        t=t, available=np.ones(N, bool), batch=64, raw_size=rng.integers(25, 800, N),
        delay=rng.uniform(4, 7, N), actual_delay=rng.uniform(3., 9., N),
        global_acc=.3, local_acc=rng.uniform(.1, .5, N),
        rms_loss=rng.uniform(1.5, 4., N), loss_nats=rng.uniform(.5, 1.5, N),
    )


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_fedcs_overlap_and_deadline(self):
        # Second client 2 has a longer compute time than 1 but overlaps it
        # with the previous upload. Client 1 would exactly meet the deadline.
        obs = dict(rate=np.array([1., 1.25, 2.])*1e6, available=np.ones(3, bool),
                   payload_mb=1.25, control_s=.5, cpu=np.array([.1, .5, .9]),
                   deadline=2.9)
        self.assertEqual(fedcs_order(obs, 3), [0, 2])
        obs["deadline"] = 2.91
        self.assertEqual(fedcs_order(obs, 3), [0, 2, 1])

    def test_fedppo_actions_and_updated_weights(self):
        # Compare wrapped actions and weights to direct calls into PPO.
        wrapped = Native("FedPPOSource", N, K, SEED)
        torch.manual_seed(SEED)
        direct = _source("ppo.py").PPO(SimpleNamespace(num_users=N, frac=K/N),
                                        N+1, N, .001, .001, .7, 5, .2, False)
        acc, loss = np.zeros(N+1), np.zeros(N)
        for t in range(15):
            obs = observation(t)
            before = torch.random.get_rng_state()
            scores = wrapped.score(obs)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            actions, logp, values = direct.select_n_actions(acc)
            order = [action.item() for action in actions]
            self.assertEqual(order, list(np.argsort(-scores)[:K]))
            changed = [max(loss[i]-obs["loss_nats"][i], 1e-5) for i in order]
            for j, i in enumerate(order):
                r = obs["local_acc"][i] + obs["global_acc"]*changed[j]/sum(changed)
                direct.remember(acc.copy(), actions[j], logp[j], values[j], r, False)
            if t % 5 == 0:
                direct.update()
            acc[0] = obs["global_acc"]
            for i in order:
                acc[i+1], loss[i] = obs["local_acc"][i], obs["loss_nats"][i]
            mask = np.isfinite(scores)
            wrapped.feedback(mask, mask, 0., obs)
            for lhs, rhs in zip(direct.policy.parameters(), wrapped.sel.ppo.policy.parameters()):
                self.assertTrue(torch.equal(lhs, rhs))

    def test_oort_choices_pacer_and_exploration(self):
        wrapped = Native("OortSource", N, K, SEED)
        direct = _source("oort.py")._training_selector(wrapped.sel.sel.args, sample_seed=SEED)
        first = observation(0)
        sizes = np.minimum(first["raw_size"], first["batch"])
        for i in range(N):
            direct.register_client(i, dict(reward=float(sizes[i]), duration=float(first["delay"][i])))
        for t in range(100):
            obs = observation(t)
            scores = wrapped.score(obs)
            if t == 0:
                order = list(range(N))
                Random(SEED).shuffle(order)
                order = order[:K]
            else:
                order = direct.select_participant(K, feasible_clients=set(range(N)))
            self.assertEqual(order, list(np.argsort(-scores)[:K]))
            for i in order:
                direct.update_client_util(
                    i, dict(reward=float(sizes[i] * obs["rms_loss"][i]),
                            duration=float(obs["actual_delay"][i]), time_stamp=t+1, status=True))
            mask = np.isfinite(scores)
            wrapped.feedback(mask, mask, 0., obs)
            self.assertEqual(direct.round_threshold, wrapped.sel.sel.round_threshold)
        self.assertEqual(wrapped.sel.restarts, 0)


if __name__ == "__main__":
    unittest.main()
