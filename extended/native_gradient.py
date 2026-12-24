"""Compare CNN pooling to separate per-client gradients and explicit local SGD.

Run from the manuscript directory after generating the RGB arrays. Each test
begins with the same model and momentum for both calculations. No held-out
labels or model choices enter the test. Use a single CPU thread for replay.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from extended.replay import as_tensor, B, H, SEEDS
from extended.net import make_model
from experiment import sample_world


def _batch_grads(net, params, x, y):
    logits = net(x)
    obj = F.cross_entropy(logits, y, reduction="none").mean()
    return torch.autograd.grad(obj, params)


def _flat(tensors):
    return torch.cat([u.detach().reshape(-1) for u in tensors]).double()


def check(ds, seed):
    world = sample_world(ds, seed)
    images = np.load("../data/" + ds + "_rgb.npy", mmap_mode="r")
    torch.manual_seed(seed+90100)
    net = make_model(world["c"]).to(memory_format=torch.channels_last)
    # Training behaviour must not depend on groupings across participants.
    assert not any(isinstance(layer, (torch.nn.modules.batchnorm._BatchNorm,
                                     torch.nn.modules.dropout._DropoutNd))
                   for layer in net.modules())
    params = tuple(net.parameters())
    velocity = [torch.zeros_like(p) for p in params]
    errors = []
    for t, k in enumerate((6, 1, 5, 2, 4, 3)):
        clients = np.argsort(world["random"][t])[:k]
        ids = world["ids"][t, clients, :B].reshape(-1)
        x = as_tensor(images[ids])
        y = torch.tensor(world["y"][ids])
        pooled = _batch_grads(net, params, x, y)
        local = [_batch_grads(net, params, xi, yi)
                 for xi, yi in zip(x.split(B), y.split(B))]
        average = [torch.stack(items).mean(dim=0) for items in zip(*local)]
        diff = _flat(pooled) - _flat(average)
        relative = float(diff.norm() / _flat(average).norm().clamp_min(1e-15))
        assert relative < 2.e-5, (ds, seed, t, relative)
        lr = .035*(.55 + .45*math.cos(math.pi*t/(H-1)))
        with torch.no_grad():
            # Local parameter changes are averaged before adding old server momentum.
            explicit = [torch.stack([p - lr*g[j] for g in local]).mean(dim=0) - (.9*lr)*v
                        for j, (p, v) in enumerate(zip(params, velocity))]
            # The pooled step is exactly the arithmetic used by the CNN driver.
            for p, v, g in zip(params, velocity, pooled):
                v.mul_(.9).add_(g)
                p.add_(v, alpha=-lr)
        step = float((_flat(params) - _flat(explicit)).abs().max())
        assert step < 2.e-6, (ds, seed, t, step)
        errors.append((relative, float(diff.abs().max()), step))
    return errors


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = {}
    for ds in ("c10", "c100", "tiny"):
        e = np.asarray([z for seed in SEEDS for z in check(ds, seed)])
        out[ds] = dict(trials=len(e), max_relative_l2_gradient=float(e[:, 0].max()),
                       max_abs_gradient=float(e[:, 1].max()), max_abs_weight=float(e[:, 2].max()))
    print(json.dumps(out, indent=2))
