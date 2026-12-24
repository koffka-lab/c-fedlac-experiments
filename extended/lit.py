"""Hu et al. (2025) selection, adapted to the shared fixed-CPU replay layer.

The separate lit_resource.py implements flexible clocks, bandwidth and power.
This file is our own implementation based on https://arxiv.org/abs/2405.12046.
"""
import numpy as np


class History:
    """Cumulative class-count features, Eq. (10). One call per round."""
    def __init__(self):
        self.all = self.used = None

    def update(self, hist, eligible):
        h = np.asarray(hist, dtype=np.float64)
        if self.all is None:
            self.all, self.used = np.zeros_like(h), np.zeros_like(h)
        self.all += h
        count = h.sum(1)
        score = np.zeros(len(count))
        if eligible.any() and count[eligible].sum():
            score = count / count[eligible].mean()
        ref = self.used.sum(0)
        if ref.sum():
            x = ref / ref.mean() - 1.
            y = h / np.maximum(h.mean(1, keepdims=True), 1e-30) - 1.
            norm = x @ x + (y ** 2).sum(1)
            score += np.divide(((x - y)**2).sum(1), norm, out=np.zeros_like(score),
                               where=(norm > 0) & (count > 0))
        return score

    def record(self, accepted):
        self.used[accepted] = self.all[accepted]


def prune(candidates, minshare):
    """Algorithm 1 lines 8–13, with stable tie handling and original order."""
    keep = np.array(candidates, dtype=int)
    while len(keep) and minshare[keep].sum() > 1.:
        keep = np.delete(keep, np.argmax(minshare[keep]))
    return keep


class HuStream:
    """Histogram-aware comparison. The method sees batch statistics explicitly.

    size of packet in decimal MB, rates in bit/s at 1 MHz, capacity 10 MHz.
    The common replay layer may further cap, repair or reject the proposal.
    """
    def __init__(self, n, k, seed):
        self.n, self.k = n, k
        self.q = np.zeros(n)
        self.stats = History()
        self.rng = np.random.default_rng(seed)

    def score(self, obs):
        size = (obs["mb"] if "mb" in obs else obs["payload_mb"]) * 8e6
        ctrl = obs.get("ctrl", obs.get("control_s", .34188 + size/40e6))
        seconds = size / (10 * np.maximum(obs["rate"], 1e-30))
        remaining = obs["deadline"] - ctrl - obs["cpu"]
        available = obs["available"] & (remaining > 0) & (obs["rate"] > 0)
        # Eq. (16) at equal bandwidth and gamma=1, under the replay rate law.
        expected_air = self.k * seconds
        eligible = available & (expected_air <= remaining)
        if eligible.sum() < self.k:     # Eq. (19), epsilon=1
            eligible = available
        importance = self.stats.update(obs["hist"], eligible)
        # Eqs. (21)–(22), V=50 as in Table III. Fixed clock and power.
        energy = .08 + obs["pcomp"] * obs["cpu"] + obs["ptx"] * expected_air
        value = 50 * importance - self.q * energy
        order = np.lexsort((self.rng.random(self.n), -value))
        proposal = order[eligible[order]][:self.k]
        rho = np.divide(seconds, remaining, out=np.full(self.n, np.inf), where=available)
        ids = prune(proposal, rho)
        result = np.full(self.n, -np.inf)
        result[ids] = np.arange(len(ids), 0, -1)
        return result

    def feedback(self, selected, success, reward, obs):
        self.stats.record(np.asarray(success, dtype=bool))
        self.q = np.maximum(0., self.q + np.where(selected, obs["spent"], 0.)
                            - obs["budget"] / self.n)
