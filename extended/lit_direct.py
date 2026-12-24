"""Compare the learned selector with Hu on Hu's streaming radio model.

Run from comnet with python -m extended.lit_direct [--verify]. The paired
Hu control must reproduce all the stored reference rows before export.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from . import lit_resource as hu
from .lit_resource import (B, BATCH, COEFF, CYCLES, D, ENERGY, EPSILON, GAMMA,
                           K, N, N0, ROOT, ROUNDS, SEEDS, V)
from experiment import Actor, softmax
import numpy as np
import torch
from torch.nn import functional as F


class ActorOnHu(Actor):
    """Original actor update on four candidate triples and per-user prices."""
    def __init__(self, seed):
        super().__init__("C-FedLAC",seed)
        self.dual = np.zeros(N)
        self.active = True
        self.age, self.count = np.zeros(N), np.zeros(N)
        self.last = np.ones(N)
        self.rotation = np.random.default_rng(seed+99000).permutation(N)

    def select(self, t, eligible, duration, forecast, predicted_cost):
        age = np.minimum(self.age / 8.,2.)
        scarce = 1/np.sqrt(1+self.count)
        signal = self.last+.3*scarce+.25  # identical cumulative shard sizes
        speed = 8./duration
        rank = np.stack([age+.25*signal, signal+.35*age, speed+.6*age,
                         signal+.55*speed+.5*age])
        rank[0,self.rotation[(K*t+np.arange(K))%N]] += 20
        rank[:,~eligible] = -np.inf
        table = np.argsort(-rank, axis=1, kind='stable')[:,:K]
        assert eligible[table].all()
        excess = np.maximum(self.age+1-8,0)/8
        post_age = excess.mean() - excess[table].sum(1)/N
        self.f = np.column_stack([signal[table].mean(1),age[table].mean(1),
                                  scarce[table].mean(1),speed[table].mean(1),
                                  np.full(4,K/7),np.full(4,.5),
                                  predicted_cost[table].sum(1)/(N*ENERGY),
                                  forecast[table].max(1)/D,post_age])
        self.probs = softmax(self.f@self.theta)
        self.index = self.rng.choice(len(table),p=self.probs)
        return table[self.index]

    def feedback(self, selected, good, local, gain, cost):
        self.age += 1
        self.age[selected] = 0
        self.count[good] += 1
        self.last[good] = local
        reward = (np.clip(15*gain,-1,1) + .08*len(good)
                  - .5*(len(good)!=len(selected)) - .02*cost.sum())
        self.step(reward, cost / ENERGY)
        return reward


def replay(seed, env, x, labels, actor):
    torch.manual_seed(seed)
    model = hu.make_model(10)
    bits = 32 * sum(p.numel() for p in model.parameters())
    arrivals, batches, beta, power, clocks, gains, tie = env
    history = hu.History()
    q, spent = np.zeros(N), np.zeros(N)
    rows = []
    policy = "ActorOnHu" if actor else "HuAlgorithm1"
    for t in range(ROUNDS):
        fmax = clocks[t]
        predicted = bits * K / (GAMMA*B*np.log2(1+power*beta*K/(B*N0)))
        feasible = D - predicted >= CYCLES / fmax
        freq = fmax.copy()
        if feasible.sum() < EPSILON*K:
            feasible = CYCLES / fmax < D
        else:
            freq[feasible] = CYCLES/(D-predicted[feasible])
        cpu_j = COEFF*CYCLES*freq**2
        remaining = D-CYCLES/freq
        estimated = cpu_j + predicted*power
        if actor is None:
            importance = history.update(arrivals[t],feasible)
            rank = V*importance-q*estimated
            order = np.lexsort((tie[t],-rank))
            selected = order[feasible[order]][:K]
        else:
            selected = actor.select(t,feasible,CYCLES/fmax+predicted,
                                    CYCLES/freq+predicted,estimated)
        assert len(set(selected)) == K and feasible[selected].all()

        # Both arms now use precisely the same channel and optimizer.
        cost = np.zeros(N)
        cost[selected] = cpu_j[selected]
        a = power * gains[t] / (B*N0)
        need = np.full(N, np.inf)
        for j in selected:
            need[j] = hu.minimum_share(a[j],bits/(B*remaining[j]))
        good = hu.prune(selected,need)
        gap, gain, reward = 0., 0., 0.
        local = np.array([])
        if len(good):
            rho, gap = hu.solve_p3(need[good], a[good], q[good]*power[good]*bits*math.log(2.)/B)
            tx = np.expm1(math.log(2.)*bits/(B*remaining[good]*rho)) * rho * B*N0 / gains[t,good]
            assert np.all(tx <= power[good]+1e-9) and np.all(tx >= 0.)
            assert abs(rho.sum()-1.) < 1e-10 and np.all(rho >= need[good]-1e-12)
            rate = B*rho*np.log1p(tx*gains[t,good]/(B*N0*rho))/math.log(2.)
            assert np.allclose(CYCLES/freq[good]+bits/rate,D,atol=1e-9,rtol=0)
            cost[good] += tx * remaining[good]
        q = np.maximum(q+cost-ENERGY,0.)
        spent += cost
        if actor is None:
            history.record(good)
        if len(good):
            ix = batches[t,good].ravel()
            assert np.all((ix>=0)&(ix<50000))
            model.zero_grad(set_to_none=True)
            logits = model(x[ix])
            loss = F.cross_entropy(logits,labels[ix])
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(p.grad,alpha=-.03)
                if actor:
                    local = F.cross_entropy(logits,labels[ix],reduction='none')
                    local = local.reshape(-1,BATCH).mean(1).numpy()/math.log(10.)
                    after = F.cross_entropy(model(x[ix]),labels[ix])
                    gain = float(loss-after)
        if actor:
            reward = actor.feedback(selected,good,local,gain,cost)
        base = dict(seed=seed,policy=policy,step=t+1,bits=bits,
                    scheduled=sum(1<<int(i) for i in selected),
                    delivered=sum(1<<int(i) for i in good),received=len(good),
                    joules=cost.sum(),energy_queue=q.sum(),p3_gap=gap)
        if actor:
            base.update(index=actor.index,gain=gain,reward=reward,
                        theta_l2=np.linalg.norm(actor.theta),price_l1=actor.dual.sum())
        rows.append(base)
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(batch).argmax(1) for batch in x[50000:].split(256)])
        accuracy = int((pred==labels[50000:]).sum()) / len(pred)
    digest = hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters()))
    return rows, dict(seed=seed,policy=policy,accuracy=accuracy,
                      delivered=sum(d['received'] for d in rows),joules_per_round=spent.sum()/ROUNDS,
                      excess_clients=int((spent/ROUNDS>ENERGY).sum()),final_model=digest.hexdigest())


def holm(ps):
    p = np.asarray(ps)
    order = np.argsort(p)
    ans = np.empty_like(p)
    ans[order] = np.minimum(1.,np.maximum.accumulate(np.arange(p.size,0,-1)*p[order]))
    return ans


def paired(plan, actor, control):
    assert [r['seed'] for r in actor]==[r['seed'] for r in control]==SEEDS
    rows = []
    signs = np.array(list(itertools.product([-1.,1.],repeat=len(SEEDS))))
    for metric in plan["metrics"]:
        a,h = [np.array([r[metric] for r in rows_]) for rows_ in (actor,control)]
        delta = a-h
        p = float((abs(signs@delta)>=abs(delta.sum())-1e-10).mean())
        bootstrap = np.random.default_rng(2910).choice(delta,(20000,len(SEEDS))).mean(1)
        lo,hi = np.quantile(bootstrap,[.025,.975])
        rows.append(dict(metric=metric,ActorOnHu=a.mean(),HuAlgorithm1=h.mean(),
                         difference=delta.mean(),low=lo,high=hi,p=p))
    with (ROOT/'lit_paired.csv').open() as fp:
        old = [float(d['p']) for d in csv.DictReader(fp)]
    new = [r["p"] for r in rows]
    for row,p3,p9 in zip(rows,holm(new),holm(new+old)):
        row.update(p_holm3=p3,p_holm9=p9)
        positive = row['difference'] * (-1 if row['metric']=='joules_per_round' else 1) > 0
        row['winner_holm3'] = ('ActorOnHu' if positive else 'HuAlgorithm1') if p3<=.05 else 'inconclusive'
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args = parser.parse_args()
    plan = json.loads((ROOT/'lit_direct_plan.json').read_text())
    assert plan['seeds'] == SEEDS
    for name, sha in plan['original_files'].items():
        assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==sha, name
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with np.load(hu.DATA/'c10.npz') as f:
        train = f['y']
        y = torch.from_numpy(np.r_[train,f['z']]).long()
    x = torch.from_numpy(np.load(hu.DATA/'c10_rgb.npy')).permute(0,3,1,2).float()/64.-2.
    assert len(x)==len(y)==60000
    control, actors, rounds = [], [], []
    for filename in ['lit_runs.csv','lit_rounds.csv']:
        with (ROOT/filename).open() as f:
            keys = ['seed'] + (['step'] if filename=='lit_rounds.csv' else [])
            ref = {tuple(int(r[k]) for k in keys):r for r in csv.DictReader(f) if r['policy']=='HuAlgorithm1'}
            if filename=='lit_runs.csv': old_totals=ref
            else: old_steps=ref
    for seed in SEEDS:
        env = hu.world(seed,train)
        steps, result = replay(seed,env,x,y,None)
        for d in steps:
            assert old_steps[(seed,d['step'])] == {k:str(v) for k,v in d.items()}
        assert old_totals[(seed,)] == {k:str(v) for k,v in result.items()}
        control.append(result)
        steps, result = replay(seed,env,x,y,ActorOnHu(seed))
        actors.append(result)
        rounds.extend(steps)
        print(seed, "control reproduced, actor evaluated",flush=True)
    print('480 Hu control rounds and 12 final models exactly matched')
    contrasts = paired(plan,actors,control)
    for name, records in [('runs',actors),('rounds',rounds),('paired',contrasts)]:
        hu.write(records,ROOT/('lit_direct_'+name+'.csv'),args.verify)
    for row in contrasts:
        print(row)


if __name__ == '__main__':
    main()
