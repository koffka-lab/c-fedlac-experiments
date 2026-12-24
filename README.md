# Wireless federated scheduling under service budgets

Research package for **When can wireless federated learning meet its service budgets? Client scheduling, fairness and the limits of one-round admission** by Koffka Khan, The University of the West Indies.

[Comparison tables](Comparisons.md) · [Outcome by comparator](results/winners.csv) · [Paired inference](results/paired.csv) · [Run table](results/runs.csv) · [Independent audit](results/audit.json)

## What was run

This is a revised CPU experiment with a new simulator, classifier, admission rule, proof and statistical protocol. It replaces the earlier GPU evidence for the scientific claims made in this study. The old experiments have different traffic definitions, target metrics, workloads and learned models. Their success rates cannot be subtracted from these results to estimate improvement.

The primary experiment evaluates 15 policies and variants on the official CIFAR-10 and CIFAR-100 test splits and the labelled Tiny ImageNet validation split, after learning a linear softmax classifier on 240 fixed visual features. The controlled service workload reserves 4.351528 decimal MB per model. The separate packet experiment transmits only the classifier bytes. Network timings and joules are simulated. On-time clients train a real local batch and their matrices are averaged. The simulator charges failed attempts, which need no local gradient calculation because the update would be discarded.

The nominal endpoint combines all five mean limits, at least 500 successful client returns in 100 rounds and no failed dispatches. C-FedLAC and five comparators achieve all 36 nominal dataset–seed cases. A fixed six-client one-pass comparison also repairs age violations for external rankings. The number of adjusted accuracy wins drops from 23 of 33 to 12 of 33, with the remaining contrasts inconclusive. No method meets the joint endpoint on the original shock seeds. The paper treats those outcomes as operator trade-offs.

The primary run grid and its source checksums are in protocol.json and frozen.sha256. One exploratory pilot used seed 6000 before the grid was fixed. Post-protocol tests cover packet size, continuation and the small-pool allocation frontier. The packet experiment uses the original seeds. The continuation experiment also evaluates seeds 8101–8112. The 612 continuation runs include 36 repeated controls.

## Reproduction

Run these commands from this directory on a Linux CPU with Python 3.12.16. Data downloads require internet access. No GPU, server account, pretrained weights, external API or private inputs are needed.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash reproduce.sh verify
WORKERS=5 bash reproduce.sh full
```

The fast verification hashes the files, runs six unit tests, reconstructs the radio and battery traces from the selected clients and seeds, and checks all rows of the comparator table. It runs offline after dependencies are installed. The full command generates new inputs in a temporary directory, trains all configurations, reruns the extra studies, regenerates tables and plots, then compares the newly generated results and figures against the archive. It prints the temporary path and leaves it for inspection. Allow several GB of disk space. See [DATA.md](DATA.md) for archive hashes, extraction and data terms. Use the official distribution sites for raw data. We do not redistribute image archives, model checkpoints or the previous private archive.

## Files and interpretation

| Path | Purpose |
|---|---|
| experiment.py, baselines.py | Frozen online learning, wireless execution and selectors |
| prepare.py | Download and independently hash all three archives, partition official splits and extract descriptors |
| analyse.py, tables.py, plots.py, outcomes.py | Generate numerical summaries, manuscript tables, four vector figures and per-baseline results |
| head.py, head_diagnostic.py | Actual packet-size experiment and irreversible age failures |
| viability.py | Post-protocol nine-round continuation screen and fresh-seed comparisons |
| frontier.py | Exhaustive feasible-set and bandwidth test over 480 ten-client pools at ten resource settings |
| audit.py, test_*.py | Independent network replay, data integrity tests and numerical checks of propositions |
| results/runs.csv, results/summary.csv | Per-run metrics and final model fingerprints, then means and standard deviations |
| results/traces/*.npz | Seed × method × round × measure. Each archive includes column, method and seed labels. The integer masks are exact in float64 |
| results/curves.csv.gz | Average control trajectories by condition |
| results/paired.csv, results/winners.csv | All 1,512 signed contrasts and the eleven-comparator decision summary |
| results/mechanisms.csv | Equality of final weights and per-round schedule matches |
| results/head*.csv, results/continuation.csv | Additional runs, including model and trace digests and the six observed exposure obstructions |
| results/frontier.csv | Largest supported set, with zero denoting no qualifying set of five to seven |
| results/replay.json, results/audit.json | Repeat execution counts and independent consistency checks |

Accuracy and miss columns in runs.csv are fractions. In paired.csv, accuracy, joint and miss differences are percentage points. Differences are C-FedLAC minus comparator. Smaller values are better for energy and misses. Tests are paired within dataset, scenario and endpoint, using all 4,096 sign assignments, with Holm correction over the eleven comparators. The three ablations have a separate correction. Confidence intervals are pointwise paired percentiles. Identical means all 12 observed differences vanish, while inconclusive denotes a test without an adjusted difference. Neither establishes population equivalence.

FedPPO and Hu are testbed adaptations. ELCS and Hermes are mechanism proxies based on published descriptions. FedCS and Oort are simplified rankings. See baselines.py for implementation details, resources and exclusions. A proxy outcome does not establish a ranking against a native implementation. The study treats payments as accounting under managed participation.

## Verification record

Independent raw-data downloads and re-extraction produced three byte-identical feature files. Re-running the main study on this CPU with five workers after the initial seven-worker run reproduced all 432 intermediate files (216 JSON and 216 trace archives), all 18 consolidated archives and five numerical outputs byte-for-byte. Both packet and continuation checks reproduced exactly on repeat execution. The independent audit accounts for 324,000 main rounds, 1,655,233 client dispatches and 1,650,011 successful returns. The nine negative-control mutations were all detected. These tests establish same-stack reproducibility. A different BLAS library, JPEG decoder, processor or plotting stack may yield numerical or byte-level differences.


## Sources and attribution

See the original works for their respective complete methods.

- Zhao et al., [FedPPO](https://doi.org/10.1109/TCCN.2025.3547751) and [reference implementation](https://github.com/zzy211/fedppo/tree/614b01838ff5d7b8af1a6afc4d272dd94cda85e8)
- Hu et al., [Energy-efficient federated edge learning with streaming data](https://doi.org/10.1109/TCOMM.2024.3443731)
- Zhou et al., [Joint client selection and resource allocation for federated edge learning with imperfect CSI](https://doi.org/10.1016/j.comnet.2024.110914)
- Chen et al., [Hermes](https://doi.org/10.1016/j.comnet.2026.112204)
- Nishio and Yonetani, [FedCS](https://doi.org/10.1109/ICC.2019.8761315)
- Lai et al., [Oort](https://www.usenix.org/conference/osdi21/presentation/lai)
