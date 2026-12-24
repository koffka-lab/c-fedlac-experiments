"""Source-backed participant selectors plus a FedCS Algorithm 3 implementation.

Fetch reviewed upstream files with 'python -m extended.native --fetch'.
Every import verifies an exact file digest. No external evaluation driver, model,
test split, all-client pretraining, optimiser state or private input is loaded.
"""
import argparse
import ast
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from random import Random
import tempfile
from types import ModuleType, SimpleNamespace
from urllib.request import urlopen

import numpy as np


SOURCES = {
    "oort.py": (
        "https://raw.githubusercontent.com/SymbioticLab/Oort/"
        "05a3aa1677a10f8e621055b1626ef82e73d09759/oort/oort.py",
        "9f1cbde67e591a1a13b075212e4417e4dd885969229bcc383152662b59552f7f",
    ),
    "ppo.py": (
        "https://raw.githubusercontent.com/zzy211/fedppo/"
        "614b01838ff5d7b8af1a6afc4d272dd94cda85e8/src/ppo_server/ppo.py",
        "6a1406392ac54df0da215ef0117c277075682dd743364a3d278054fab9d6ded9",
    ),
}
CACHE = Path(os.getenv("CFEDLAC_SOURCE_CACHE", "~/.cache/cfedlac-sources")).expanduser()


def _verified(name, fetch=False):
    url, digest = SOURCES[name]
    path = CACHE / name
    if not path.exists():
        if not fetch:
            raise FileNotFoundError("Run python -m extended.native --fetch first")
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=75) as response:
            buf = response.read()
        if sha256(buf).hexdigest() != digest:
            raise ValueError("Unexpected upstream digest for " + name)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(buf)
        os.replace(tmp.name, path)
    buf = path.read_bytes()
    if sha256(buf).hexdigest() != digest:
        raise ValueError("Unexpected local digest for " + name)
    return buf


@lru_cache(maxsize=2)
def _source(name):
    """Load only the reviewed, pinned training module from the local cache."""
    code = _verified(name)
    module = ModuleType("selector_" + name[:-3])
    module.__file__ = str(CACHE / name)
    tree = ast.parse(code, filename=module.__file__)
    if name == "oort.py":
        # Only its testing selector depends on the commercial LP solver.
        first = tree.body[0]
        if not (isinstance(first, ast.ImportFrom) and first.module == "utils.lp"):
            raise RuntimeError("Unexpected Oort module structure")
        tree.body = [node for node in tree.body[1:]
                     if getattr(node, "name", "") not in
                     {"create_testing_selector", "_testing_selector"}]
    else:
        import torch
        if torch.cuda.is_available():
            raise RuntimeError("Use CPU-only PyTorch or hide CUDA devices for replication")
    exec(compile(tree, module.__file__, "exec"), module.__dict__)
    return module


def fedcs_order(obs, cap):
    """Nishio & Yonetani, Algorithm 3 with fixed broadcast time and full candidate pool."""
    rate = np.asarray(obs["rate"], float)
    payload = float(obs["payload_mb"])
    bandwidth = float(obs.get("bandwidth_mhz", 10.0))
    uplink = 8e6 * payload / (rate * bandwidth)
    candidates = list(map(int, np.flatnonzero(obs["available"])))
    elapsed = 0.0
    accepted = []
    while candidates and len(accepted) < cap:
        def incremental(i):
            return uplink[i] + max(0., obs["cpu"][i] - elapsed)
        client = min(candidates, key=incremental)
        candidates.remove(client)
        trial = elapsed + incremental(client)
        if obs["control_s"] + trial < obs["deadline"]:
            elapsed = trial
            accepted.append(client)
    return accepted


class _Oort:
    """Separate legacy NumPy RNG state for each upstream training selector."""
    def __init__(self, n, cap, seed):
        self.n, self.cap = n, cap
        self.warm_rng = Random(int(seed))
        args = SimpleNamespace(
            exploration_factor=.9, exploration_decay=.95, exploration_min=.2,
            exploration_alpha=.3, round_threshold=10., sample_window=5.,
            pacer_step=20, pacer_delta=5., blacklist_rounds=-1,
            blacklist_max_len=.3, clip_bound=.98, round_penalty=2., cut_off_util=.7)
        self.rng_state = np.random.RandomState(seed).get_state()
        with self.rng():
            self.sel = _source("oort.py")._training_selector(args, sample_seed=int(seed))
        self.restarts = 0

    @contextmanager
    def rng(self):
        old = np.random.get_state()
        np.random.set_state(self.rng_state)
        try:
            yield
        finally:
            self.rng_state = np.random.get_state()
            np.random.set_state(old)

    def order(self, obs):
        if not self.sel.totalArms:
            self.sizes = np.minimum(obs["raw_size"], obs["batch"])
            for i in range(self.n):
                self.sel.register_client(i, dict(reward=float(self.sizes[i]),
                                                 duration=float(obs["delay"][i])))
        feasible = list(map(int, np.flatnonzero(obs["available"])))
        if len(feasible) <= self.cap:
            return feasible
        # Like training/helper/clientSampler.py, draw the first cohort uniformly.
        # The original getTopK indexes beyond its support when fewer than
        # exploitLen + 1 clients have feedback. Restart only in that case.
        tried = sum(self.sel.totalArms[i]["count"] > 0 for i in feasible)
        explore = max(self.sel.exploration*self.sel.decay_factor, self.sel.exploration_min)
        if tried <= int(self.cap * (1 - explore)):
            self.restarts += int(obs["t"] > 0)
            self.warm_rng.shuffle(feasible)
            return feasible[:self.cap]
        with self.rng():
            return self.sel.select_participant(self.cap, feasible_clients=set(feasible))

    def feedback(self, success, obs):
        for i in np.flatnonzero(success):
            reward = float(self.sizes[i] * obs["rms_loss"][i])
            self.sel.update_client_util(
                int(i), dict(reward=max(reward, 1e-10), duration=float(obs["actual_delay"][i]),
                             time_stamp=int(obs["t"])+1, status=True))


class _FedPPO:
    """Use the upstream categorical sampler, rollout buffer and optimizer."""
    def __init__(self, n, cap, seed):
        import torch
        self.n, self.cap = n, cap
        args = SimpleNamespace(num_users=n, frac=np.nextafter(cap/n, 0.))
        # n * frac must not be slightly greater than the intended integer
        # inside the upstream 'while len(unique) < n * frac' loop.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.ppo = _source("ppo.py").PPO(args, n+1, n, .001, .001, .7, 5, .2, False)
            self.rng_state = torch.random.get_rng_state()
        self.state = np.zeros(n+1)
        self.last = np.zeros(n)

    def order(self, obs):
        import torch
        with torch.random.fork_rng(devices=[]):
            torch.random.set_rng_state(self.rng_state)
            self.draws = self.ppo.select_n_actions(self.state)
            self.rng_state = torch.random.get_rng_state()
        self.clients = np.asarray([action.item() for action in self.draws[0]], int)
        if len(self.clients) != self.cap:
            raise RuntimeError("Unexpected upstream batch size")
        return self.clients

    def feedback(self, success, obs):
        ids = self.clients
        landed = success[ids]
        new = np.asarray(obs["loss_nats"])
        gain = np.where(landed, np.maximum(self.last[ids] - new[ids], 1e-5), 0.)
        acc = np.asarray(obs["local_acc"])
        reward = np.where(landed, acc[ids], 0.) + obs["global_acc"]*gain/max(gain.sum(), 1e-5)
        for a, logp, val, r in zip(*self.draws, reward):
            self.ppo.remember(self.state.copy(), a, logp, val, float(r), False)
        if int(obs["t"]) % 5 == 0:
            self.ppo.update()
        self.state[0] = obs["global_acc"]
        self.state[1:][success] = acc[success]
        self.last[success] = new[success]


class Native:
    """Use the same descending-score interface and dispatch filter as the benchmark."""
    def __init__(self, name, n, k, seed):
        self.name, self.n, self.k = name, n, k
        self.sel = None
        if name == "FedPPOSource":
            self.sel = _FedPPO(n, k, seed)
        elif name == "OortSource":
            self.sel = _Oort(n, k, seed)
        elif name != "FedCSGreedy":
            raise ValueError(name)

    def score(self, obs):
        order = self.sel.order(obs) if self.sel else fedcs_order(obs, self.k)
        score = np.full(self.n, -np.inf)
        score[np.asarray(order, int)] = np.arange(len(order), 0, -1)
        return np.where(obs["available"], score, -np.inf)

    def feedback(self, selected, success, reward, obs):
        if self.sel:
            self.sel.feedback(np.asarray(selected, bool) & np.asarray(success, bool), obs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    opt = parser.parse_args()
    for source in SOURCES:
        print(source, sha256(_verified(source, fetch=opt.fetch)).hexdigest())
