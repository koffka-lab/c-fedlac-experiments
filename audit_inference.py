"""Recompute paired tests from the archived run table without importing the analysis."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
cfg = json.loads((root / "protocol.json").read_text())
pairs = pd.read_csv(root / "results/paired.csv")
runs = pd.read_csv(root / "results/runs.csv")
n_seeds = len(cfg["seeds"])
signs = 1 - 2 * ((np.arange(2 ** n_seeds)[:, None] >> np.arange(n_seeds)) & 1)
groups = {"main": cfg["baselines"], "ablations": ["NoGuard", "NoAge", "NoDual"]}
total = 0

for (dataset, scenario, family, metric), table in pairs.groupby(
    ["dataset", "scenario", "family", "metric"], sort=False
):
    assert dataset in cfg["datasets"] and scenario in cfg["scenarios"]
    assert sorted(table.baseline) == sorted(groups[family]) and metric in cfg["measures"]
    sample = runs[(runs.dataset == dataset) & (runs.scenario == scenario)]
    sample = sample.pivot(index="seed", columns="method", values=metric)
    assert list(sample.index) == cfg["seeds"]
    difference = sample[["C-FedLAC"]].values - sample[table.baseline].values
    effect = difference.mean(axis=0) * (100 if metric in ["joint", "accuracy", "miss"] else 1)
    # Enumerate binary signs rather than using the generator from analyse.py.
    observed = np.abs(difference.mean(axis=0))
    simulated = np.abs(signs @ difference / n_seeds)
    raw = (simulated + 1e-10 >= observed).mean(axis=0)
    # At each distinct threshold, count the tests that have yet to be rejected.
    corrected = np.array([
        min(1., max((raw >= q).sum() * q for q in set(raw) if q <= pi))
        for pi in raw
    ])
    for col, value in [("p", raw), ("p_holm", corrected), ("difference", effect)]:
        np.testing.assert_allclose(table[col], value, atol=1e-7, rtol=0)
    for j, row in enumerate(table.itertuples()):
        if corrected[j] > .05:
            expected = "identical" if np.max(np.abs(difference[:, j])) < 1e-12 else "inconclusive"
        else:
            better = effect[j] < 0 if metric in ["miss", "energy"] else effect[j] > 0
            expected = "C-FedLAC" if better else row.baseline
        assert expected == row.winner, (row, expected)
        total += 1

assert total == len(cfg["datasets"]) * len(cfg["scenarios"]) * len(cfg["measures"]) * (len(cfg["methods"]) - 1)
print(total, "paired differences, exact tests, adjusted tests and outcome labels verified")
