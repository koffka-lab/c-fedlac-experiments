"""Client selection on the common testbed, independent NumPy implementations.

FedPPO is a no-clustering adaptation informed by Zhao et al. (2025) and
github.com/zzy211/fedppo. Hu implements the fixed-resource specialization of
Hu et al. (2025), Eqs. (10), (12), (15), (21). ELCS and Hermes are proxies for
Zhou et al. (2025) and Chen et al. (2026), based on their public descriptions.
None of these runs reproduces the source paper's end-to-end experiment.

Use a fresh Baseline per trajectory. Call score(pre_round) ONCE, then feedback
with the actual selections and completed transfers. The driver adds post-round
telemetry to obs only after executing those actions.
"""
import numpy as np


class _Network:
    """Two hidden tanh layers, independent Adam moments for each parameter."""

    def __init__(self, rng, inputs, outputs):
        self.params = []
        for fanin, fanout in ((inputs, 64), (64, 64), (64, outputs)):
            bound = 1.0 / np.sqrt(fanin)
            self.params.extend((rng.uniform(-bound, bound, size=(fanin, fanout)),
                                rng.uniform(-bound, bound, size=fanout)))
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, x):
        w, b, u, c, f, g = self.params
        h1 = np.tanh(x @ w + b)
        h2 = np.tanh(h1 @ u + c)
        return h2 @ f + g, (x, h1, h2)

    def backward(self, cache, d):
        x, h1, h2 = cache
        d2 = (d @ self.params[4].T) * (1. - h2*h2)
        d1 = (d2 @ self.params[2].T) * (1. - h1*h1)
        return (x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d, d.sum(0))

    def step(self, cache, d):
        grad = self.backward(cache, d)
        self.t += 1
        a = 1.0 - 0.9**self.t
        b = 1.0 - 0.999**self.t
        for p, m, v, g in zip(self.params, self.m, self.v, grad):
            m *= .9
            m += .1 * g
            v *= .999
            v += .001 * g*g
            p -= .001 * (m/a) / (np.sqrt(v/b) + 1e-8)


def _categorical(logits, mask):
    z = np.where(mask, logits, -np.inf)
    ez = np.exp(z - z.max(axis=1, keepdims=True))
    return ez / ez.sum(axis=1, keepdims=True)


def _policy_derivative(probs, actions, old, advantage):
    """Gradient of negative clipped surrogate minus .01 times entropy."""
    row = np.arange(len(actions))
    ratio = probs[row, actions] / old
    active = np.where(advantage >= 0, ratio <= 1.2, ratio >= .8)
    grad = -probs.copy()
    grad[row, actions] += 1
    grad *= (-ratio * advantage * active)[:, None]
    plogp = probs * np.log(np.maximum(probs, 1e-300))
    grad += .01 * (plogp - probs * plogp.sum(1, keepdims=True))
    return grad / len(actions)


class _FedPPO:
    def __init__(self, rng, n, k):
        self.rng = rng
        self.k = k
        self.actor = _Network(rng, n+1, n)
        self.critic = _Network(rng, n+1, 1)
        self.state = np.zeros(n+1)
        self.data = []

    def score(self, obs):
        # Equivalent to categorical draws with duplicates rejected. Preserve
        # order and exact conditional action masks for likelihood ratios.
        self.loss = np.array(obs["loss"], copy=True)
        logits = self.actor.forward(self.state)[0]
        available = np.asarray(obs["available"], dtype=bool)
        sample = np.where(available, logits + self.rng.gumbel(size=len(logits)), -np.inf)
        order = np.argsort(-sample)[:min(self.k, int(available.sum()))]
        masks = np.broadcast_to(available, (len(order), len(logits))).copy()
        for j, client in enumerate(order):
            masks[j+1:, client] = False
        self.actions, self.masks = order, masks
        score = np.full(len(logits), -np.inf)
        score[order] = np.arange(len(order), 0, -1)
        return score

    def feedback(self, success, obs):
        indices = self.actions
        ok = success[indices]
        loss = obs.get("post_loss", obs["loss"])
        local = obs.get("local_acc")
        if local is None:
            local = np.exp(-np.asarray(loss))
        global_acc = float(obs.get("global_acc", self.state[0]))
        if len(indices):
            gain = np.where(ok, np.maximum(self.loss[indices] - loss[indices], 1e-5), 0.)
            reward = np.where(ok, local[indices], 0.) + global_acc * gain/max(gain.sum(), 1e-5)
            self.data.append((self.state.copy(), self.masks, indices, reward))
        self.state[0] = global_acc
        self.state[1:][success] = local[success]
        if (obs["t"] + 1) % 5 == 0 and self.data:
            self.train()
            self.data.clear()

    def train(self):
        states, masks, actions, rewards = zip(*self.data)
        x = np.stack(states)
        rid = np.repeat(np.arange(len(x)), [len(a) for a in actions])
        mask = np.concatenate(masks)
        a = np.concatenate(actions)
        returns = np.concatenate(rewards)
        for i in range(len(returns)-2, -1, -1):
            returns[i] += .7 * returns[i+1]
        returns -= returns.mean()
        returns /= returns.std(ddof=int(len(returns) > 1)) + 1e-7
        value = self.critic.forward(x)[0][:, 0]
        adv = returns - value[rid]
        old = None
        for _ in range(5):
            logits, memo = self.actor.forward(x)
            p = _categorical(logits[rid], mask)
            if old is None:
                old = p[np.arange(len(a)), a]
            grad = _policy_derivative(p, a, old, adv)
            # Accumulate draws sharing the same pre-round state.
            gradient = np.add.reduceat(grad, np.r_[0, np.cumsum([len(v) for v in actions[:-1]], dtype=int)], axis=0)
            self.actor.step(memo, gradient)
            v, memo = self.critic.forward(x)
            delta = np.bincount(rid, v[rid, 0]-returns, minlength=len(x)) / len(a)
            self.critic.step(memo, delta[:, None])


class Baseline:
    """Selector only. Higher scores rank first. Minus infinity excludes a client."""

    def __init__(self, name, n, k, seed):
        if name not in ("FedPPO", "Hu", "ELCS", "Hermes"):
            raise ValueError(name)
        if not 0 < k <= n:
            raise ValueError((n, k))
        self.name, self.n, self.k = name, n, k
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros(n)
        if name == "FedPPO":
            self.ppo = _FedPPO(self.rng, n, k)
        if name == "ELCS":
            # A weak, zero-centred prior for log(actual/predicted delay).
            self.mass, self.total, self.sq = 10, 0., 10 * .15**2
        if name == "Hermes":
            self.count = np.zeros(n)
            self.time = np.zeros(n)
            self.quality = np.zeros(n)
            self.next_block = self.block = 0

    def score(self, obs):
        avail = np.asarray(obs["available"], dtype=bool)
        if self.name == "FedPPO":
            return self.ppo.score(obs)
        if self.name == "Hu":
            return self._hu(obs, avail)
        if self.name == "ELCS":
            return self._elcs(obs, avail)
        return self._hermes(obs, avail)

    def _hu(self, o, avail):
        # Fixed CPU clock and uplink. Retain clients within the predicted
        # deadline, replacing the original post-training bandwidth pruning.
        eligible = avail & (o["delay"] <= o["deadline"])
        if not eligible.any():
            return np.full(self.n, -np.inf)
        size = o["size"]
        imp = size / max(size[eligible].mean(), 1e-12)
        used = o["count"] > 0
        if used.any():
            y = o["loss"]
            x = np.average(y[used], weights=size[used])
            imp = imp + (x-y)**2 / (x*x + y*y + 1e-12)
        unit = o["budget"]/self.k
        val = imp - self.q * o["energy"] / (unit*unit)
        val += 1e-12*self.rng.random(self.n)
        return np.where(eligible, val, -np.inf)

    def _elcs(self, o, avail):
        # Chance-screen with lagged lognormal delay residuals. A fixed
        # allocation leaves a linear box relaxation with a cardinality cap.
        mu = self.total / self.mass
        sd = np.sqrt(max(0., self.sq / self.mass - mu*mu))
        upper = o["delay"] * np.exp(mu + 1.281551565545*sd)
        eligible = avail & (upper <= o["deadline"])
        val = o["size"] * o["loss"] - 0.5 * o["energy"] * self.k / o["budget"]
        return np.where(eligible & (val > 0.), val, -np.inf)

    def _hermes(self, o, avail):
        # Under a single job there are no cross-job matching conflicts.
        t = o["t"]
        if t >= self.next_block:
            self.block += 1
            self.next_block = t + self.block
            denom = np.maximum(1., self.count)
            bonus = np.sqrt(2. * np.log(t + 2.) / denom)
            latency = np.maximum(0., self.time / denom - bonus)
            quality = np.minimum(1., self.quality / denom + bonus)
            price = self.k / o["budget"]
            self.index = quality - latency - (self.q * price) * (o["energy"] * price)
            # Optimism for untried arms and random order within exact ties.
            self.index[self.count == 0] = 2.
            self.index += 1e-12 * self.rng.random(self.n)
        return np.where(avail, self.index, -np.inf)

    def feedback(self, selected, success, reward, obs):
        """Uses only the feedback each documented selector requires.

        The shared network-penalized reward is deliberately not substituted
        for FedPPO's local/global accuracy contribution reward.
        """
        selected = np.asarray(selected, dtype=bool)
        success = np.asarray(success, dtype=bool) & selected
        if self.name == "FedPPO":
            self.ppo.feedback(success, obs)
            return
        elapsed = obs.get("actual_delay", obs["delay"])
        if self.name == "ELCS":
            use = selected & (elapsed > 0) & (obs["delay"] > 0)
            errors = np.log(elapsed[use] / obs["delay"][use])
            self.mass += len(errors)
            self.total += errors.sum()
            self.sq += errors @ errors
            return
        spent = obs.get("spent", obs["energy"])
        self.q = np.maximum(0., self.q + np.where(selected, spent, 0.) - obs["budget"]/self.n)
        if self.name == "Hermes":
            self.count += selected
            self.time[selected] += elapsed[selected] / obs["deadline"]
            local = obs.get("local_acc")
            if local is None:
                local = np.exp(-obs.get("post_loss", obs["loss"]))
            self.quality[success] += local[success]
