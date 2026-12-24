"""Streaming CIFAR-10 study following Hu, Chen and Larsson, Algorithm 1.

This independent reimplementation has its own channel and energy conventions.
It is deliberately separate from the common-simulator comparisons. Run from
the comnet directory after preparing the 16-pixel data. No author code needed.
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import hashlib
import io
import itertools
import math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
if __package__:
    from .lit import History, prune
    from .net import make_model
else:
    from lit import History, prune
    from net import make_model

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data"
N, K, ROUNDS, BATCH = 25, 3, 40, 32
SEEDS = list(range(17301, 17313))
POLICIES = ["HuAlgorithm1", "RandomOptimised", "RandomFullPower"]
B, N0, COEFF, D, V, ENERGY = 1.e7, 1.e-17, 1.e-25, 10., 50., 1.
GAMMA, EPSILON, CYCLES = .65, 1., 1.e8


def minimum_share(a, need):
    """Smallest rho in (0,1] with rho log2(1+a/rho)>=need, or infinity."""
    if need <= 0 or need > math.log2(1. + a):
        return np.inf
    low, high = 0., 1.
    for _ in range(60):
        mid = (low + high) / 2.
        if mid * math.log1p(a/mid) >= need * math.log(2):
            high = mid
        else:
            low = mid
    return high


def solve_p3(floor, a, weights):
    """Convex separable allocation, feasible exchanges with first-order gap.

    P3 is the sum of weights divided by rho log(1+a/rho). We allocate the
    shared surplus from a client with smallest marginal benefit to the one
    with largest marginal benefit. The gap to the linearized optimum upper
    bounds the suboptimality by convexity. Ties at zero prices split slack.
    """
    slack = max(0., 1. - floor.sum())
    rho = floor + slack/len(floor)
    def benefit(i, x):
        L = math.log1p(a[i]/x)
        return weights[i] * (L - a[i]/(x+a[i])) / ((x*L)**2)
    for _ in range(2048):
        b = np.array([benefit(i, r) for i, r in enumerate(rho)])
        target = int(np.argmax(b))
        gap = (b.max()-b) @ (rho-floor)
        obj = np.sum(weights / (rho * np.log1p(a/rho)))
        if gap <= 1.e-8 * max(1., obj):
            return rho, gap / max(1., obj)
        # Choose the donor contributing most to the gap. This avoids
        # stalling when an essentially active constraint has roundoff slack.
        donor = int(np.argmax((b.max() - b) * (rho-floor)))
        available = rho[donor] - floor[donor]
        left, right = 0., available
        if benefit(donor, floor[donor]) > benefit(target, rho[target] + right):
            for _ in range(48):
                mid = (left + right) / 2
                if benefit(donor, rho[donor]-mid) < benefit(target, rho[target]+mid):
                    left = mid
                else:
                    right = mid
        rho[donor] = max(floor[donor], rho[donor] - right)
        rho[target] += right
    raise RuntimeError("P3 optimality gap did not converge")


def world(seed, train_labels):
    rng = np.random.default_rng(seed)
    assert len(train_labels) == 50000 and np.all(np.bincount(train_labels) == 5000)
    # Split each label into five disjoint shards. Five cycles of ten labels
    # supply 25 devices with two labels each. Each device starts at one of
    # its two labels chosen uniformly and releases 50 samples every round.
    shards = {i:list(rng.permutation(np.flatnonzero(train_labels == i)).reshape(5,1000))
              for i in range(10)}
    pairs = np.concatenate([rng.permutation(10).reshape(5,2) for _ in range(5)])
    indices = np.array([np.concatenate([shards[i].pop() for i in pair]) for pair in pairs])
    assert np.array_equal(np.sort(indices.ravel()), np.arange(50000))
    releases = train_labels[indices].reshape(N, ROUNDS, -1).transpose(1,0,2)
    arrivals = np.eye(10, dtype=int)[releases].sum(2)
    batches = np.stack([np.take_along_axis(indices, rng.integers(0, (t+1)*50, (N,BATCH)), axis=1)
                        for t in range(ROUNDS)])
    beta = (1000. * np.sqrt(rng.random(N)))**(-4)
    power = 10**((rng.uniform(10., 30., N)-30.)/10.)
    fmax = rng.uniform(.02, 1.5, (ROUNDS,N))*1e9
    gain = beta * rng.exponential(size=(ROUNDS,N))
    tie = rng.random((ROUNDS,N))
    return arrivals, batches, beta, power, fmax, gain, tie


def execute(seed, policy, env, images, labels):
    torch.manual_seed(seed)
    model = make_model(10)
    bits = 32 * sum(p.numel() for p in model.parameters())
    arrivals, batches, beta, power, clocks, gains, tie = env
    history = History()
    q, spent = np.zeros(N), np.zeros(N)
    records = []
    for t in range(ROUNDS):
        fmax = clocks[t]
        # Select using large-scale gains only, Eqs. (16)–(22).
        predicted = bits * K / (GAMMA*B*np.log2(1+power*beta*K/(B*N0)))
        feasible = D - predicted >= CYCLES / fmax
        freq = fmax.copy()
        if policy == "RandomFullPower" or feasible.sum() < EPSILON * K:
            feasible = CYCLES / fmax < D
        else:
            freq[feasible] = CYCLES / (D - predicted[feasible])
        cpu_j = COEFF * CYCLES * freq**2
        remaining = D - CYCLES/freq
        importance = history.update(arrivals[t], feasible)
        rank = V * importance - q * (cpu_j + predicted*power)
        if policy != "HuAlgorithm1":
            rank[:] = 0.
        order = np.lexsort((tie[t], -rank))
        selected = order[feasible[order]][:K]
        assert len(selected) == K
        cost = np.zeros(N)
        cost[selected] = cpu_j[selected]
        # Instantaneous channel information first enters after scheduling.
        a = power * gains[t] / (B*N0)
        gap = 0.
        if policy == "RandomFullPower":
            service = bits*K/(B*np.log2(1+a[selected]*K))
            good = selected[service <= remaining[selected]]
            # Reserve power until the deadline for an unsuccessful attempt.
            cost[selected] += power[selected] * np.minimum(service, remaining[selected])
        else:
            need = np.full(N, np.inf)
            for j in selected:
                need[j] = minimum_share(a[j], bits/(B*remaining[j]))
            good = prune(selected, need)
            if len(good):
                rho, gap = solve_p3(need[good], a[good],
                                    q[good]*power[good]*bits*math.log(2.)/B)
                snr = np.expm1(math.log(2.) * bits/(B*remaining[good]*rho))
                tx = snr * rho * B*N0 / gains[t, good]
                assert np.all(tx <= power[good]+1e-9) and np.all(tx >= 0)
                assert abs(rho.sum()-1.) < 1e-10 and np.all(rho >= need[good]-1e-12)
                true_rate = B*rho*np.log1p(tx*gains[t,good]/(B*N0*rho))/math.log(2.)
                assert np.allclose(CYCLES/freq[good] + bits/true_rate, D, atol=1e-9, rtol=0)
                cost[good] += tx * remaining[good]
        # Eqs. (12),(28). All scheduled clients pay for computing. The
        # discarded gradients are skipped since the channel is independent
        # of the gradient and the model has no cross-client mutable state.
        q = np.maximum(q + cost - ENERGY, 0.)
        spent += cost
        history.record(good)
        if len(good):
            # One step of equal-weight FedAvg via a concatenated batch.
            # GroupNorm is per sample. No local or server momentum.
            ix = batches[t, good].ravel()
            assert np.all(ix < 50000)
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images[ix]), labels[ix])
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(p.grad, alpha=-.03)
        records.append(dict(seed=seed, policy=policy, step=t+1, bits=bits,
                            scheduled=sum(1 << int(i) for i in selected),
                            delivered=sum(1 << int(i) for i in good),
                            received=len(good), joules=cost.sum(), energy_queue=q.sum(),
                            p3_gap=gap))
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(batch).argmax(1) for batch in images[50000:].split(256)])
        accuracy = int((pred == labels[50000:]).sum()) / len(pred)
    digest = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters()))
    return records, dict(seed=seed, policy=policy, accuracy=accuracy,
                         delivered=sum(d['received'] for d in records),
                         joules_per_round=spent.sum()/ROUNDS,
                         excess_clients=int((spent/ROUNDS > ENERGY).sum()),
                         final_model=digest.hexdigest())


def write(rows, path, check):
    fp = io.StringIO()
    out = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    data = fp.getvalue().encode('ascii')
    if check:
        assert data == path.read_bytes(), path
    else:
        path.write_bytes(data)
    print(path.name, len(rows), hashlib.sha256(data).hexdigest(), flush=True)


def compare(results):
    signs = np.array(list(itertools.product([-1.,1.], repeat=len(SEEDS))))
    rows = []
    for metric in ['accuracy','delivered','joules_per_round']:
        x = np.array([[r[metric] for r in results if r['policy']==p] for p in POLICIES])
        for i in [1,2]:
            diff = x[0]-x[i]
            p = (np.abs(signs@diff) >= abs(diff.sum())-1.e-10).mean()
            rows.append(dict(metric=metric, control=POLICIES[i], Hu=x[0].mean(),
                             other=x[i].mean(), difference=diff.mean(), p=float(p)))
    for row in rows:
        # Holm over all six contrasts including the three outcomes.
        row['p_holm'] = min(1., max(sum(x['p'] >= y['p'] for x in rows)*y['p']
                                     for y in rows if y['p'] <= row['p']))
    return rows


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--verify', action='store_true')
    arg = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(DATA/'c10.npz') as archive:
        train_y = archive['y']
        y = torch.from_numpy(np.r_[train_y, archive['z']]).long()
    x = torch.from_numpy(np.load(DATA/'c10_rgb.npy')).permute(0,3,1,2).float()/64.-2.
    assert len(x) == len(y) == 60000
    detail, totals = [], []
    for seed in SEEDS:
        env = world(seed, train_y)
        for policy in POLICIES:
            steps, result = execute(seed, policy, env, x, y)
            detail.extend(steps)
            totals.append(result)
        print(seed, "complete", flush=True)
    write(detail, ROOT/'lit_rounds.csv', arg.verify)
    write(totals, ROOT/'lit_runs.csv', arg.verify)
    comparisons = compare(totals)
    write(comparisons, ROOT/'lit_paired.csv', arg.verify)
    for comparison in comparisons:
        print(comparison)


if __name__ == "__main__":
    main()
