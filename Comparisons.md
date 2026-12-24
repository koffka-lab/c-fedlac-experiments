# Which scheduler won?

Each cell lists **CIFAR-10 / CIFAR-100 / Tiny ImageNet** in that order.

**C** means C-FedLAC won, **B** means the named comparator won, **=** means all 12 paired observations were identical, and **?** means the adjusted test was inconclusive. Larger accuracy, joint attainment, successful-update fairness and deliveries are preferred. Lower energy and fewer missed rounds are preferred. A policy can conserve energy by declining service, so read these outcomes together.

Tests use two-sided sign flips and Holm adjustment across eleven baselines within each scenario, dataset and endpoint. The primary endpoint is nominal joint attainment. Other results are secondary or exploratory. A win over a proxy is specific to the proxy. The nominal design allows different amounts of training. The six-client design also changes exposure handling.

[Effect sizes, intervals and adjusted p-values](results/paired.csv) · [Full numerical summaries](results/summary.csv) · [Individual runs](results/runs.csv)

## 12-second deadline with a reserved packet

| Comparator | Joint | Accuracy | Fairness | Energy | Misses | Deliveries |
|---|---|---|---|---|---|---|
| PPO-Lagrangian | = / = / = | ? / ? / ? | C / ? / ? | ? / ? / ? | = / = / = | ? / ? / ? |
| FedPPO adaptation | C / C / ? | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| Hu adaptation | C / C / C | ? / C / C | C / C / C | ? / C / C | = / = / = | B / B / B |
| ELCS proxy | C / C / C | C / C / C | C / C / C | ? / B / B | = / = / = | ? / B / B |
| Hermes proxy | C / C / C | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| FedCS ranking | C / C / C | C / C / C | C / C / C | B / B / B | = / = / = | B / B / B |
| Oort ranking | C / = / = | C / C / C | C / C / C | ? / C / C | = / = / = | B / B / B |
| Random | = / = / = | ? / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| Rotation | = / = / = | ? / C / C | B / B / B | B / B / B | = / = / = | C / C / C |
| MaxAge | = / = / = | ? / C / C | B / B / B | C / C / C | = / = / = | B / B / B |
| UniformMenu | = / = / = | ? / ? / ? | ? / ? / ? | ? / B / ? | = / = / = | ? / ? / ? |

| Scheduler | Joint out of 36 | Held-out accuracy (%) | Deliveries per round | Joules per round |
|---|---:|---|---|---|
| C-FedLAC | 36 | 55.23 / 22.39 / 8.67 | 5.84 / 5.83 / 5.86 | 9.10 / 9.24 / 9.22 |
| PPO-Lagrangian | 36 | 55.25 / 22.34 / 8.66 | 5.86 / 5.83 / 5.88 | 9.12 / 9.30 / 9.22 |
| FedPPO adaptation | 9 | 53.30 / 18.07 / 7.20 | 7.00 / 7.00 / 7.00 | 10.31 / 10.21 / 10.26 |
| Hu adaptation | 0 | 54.70 / 20.11 / 7.44 | 7.00 / 7.00 / 7.00 | 9.51 / 9.80 / 9.57 |
| ELCS proxy | 0 | 52.23 / 16.98 / 5.88 | 6.26 / 6.68 / 6.94 | 7.83 / 7.73 / 7.24 |
| Hermes proxy | 0 | 53.41 / 19.35 / 7.78 | 7.00 / 7.00 / 7.00 | 10.10 / 10.23 / 10.25 |
| FedCS ranking | 0 | 53.11 / 17.95 / 6.49 | 7.00 / 7.00 / 7.00 | 8.03 / 8.03 / 8.03 |
| Oort ranking | 24 | 53.04 / 20.45 / 7.80 | 6.52 / 7.00 / 6.99 | 9.36 / 10.34 / 10.25 |
| Random | 36 | 54.62 / 20.59 / 7.95 | 7.00 / 7.00 / 7.00 | 10.34 / 10.34 / 10.34 |
| Rotation | 36 | 54.66 / 20.42 / 7.85 | 5.00 / 5.00 / 5.00 | 6.30 / 6.30 / 6.30 |
| MaxAge | 36 | 54.88 / 20.80 / 8.03 | 7.00 / 7.00 / 7.00 | 10.29 / 10.29 / 10.29 |
| UniformMenu | 36 | 55.18 / 22.21 / 8.64 | 5.82 / 5.84 / 5.86 | 9.12 / 9.12 / 9.20 |

Counts out of 36 are descriptive. The same 12 radio seeds recur across datasets.

## Six requests, one pass and age repair

| Comparator | Joint | Accuracy | Fairness | Energy | Misses | Deliveries |
|---|---|---|---|---|---|---|
| PPO-Lagrangian | = / = / = | ? / ? / ? | ? / ? / ? | ? / ? / ? | = / = / = | = / = / = |
| FedPPO adaptation | = / = / = | C / C / C | C / C / C | C / C / C | = / = / = | = / = / = |
| Hu adaptation | = / = / = | ? / ? / C | C / C / C | B / ? / B | = / = / = | = / = / = |
| ELCS proxy | ? / C / C | ? / C / C | C / C / C | B / B / B | = / = / = | ? / C / C |
| Hermes proxy | = / = / = | C / C / C | C / C / C | ? / C / C | = / = / = | = / = / = |
| FedCS ranking | ? / ? / ? | C / C / C | C / C / C | B / B / B | = / = / = | ? / ? / ? |
| Oort ranking | ? / = / = | ? / ? / ? | C / C / C | ? / C / C | = / = / = | ? / = / = |
| Random | = / = / = | ? / ? / ? | ? / C / C | C / C / C | = / = / = | = / = / = |
| Rotation | = / = / = | ? / ? / ? | B / B / B | C / C / C | = / = / = | = / = / = |
| MaxAge | = / = / = | ? / ? / ? | B / B / B | C / C / C | = / = / = | = / = / = |
| UniformMenu | = / = / = | ? / ? / ? | ? / ? / ? | ? / ? / ? | = / = / = | = / = / = |

| Scheduler | Joint out of 36 | Held-out accuracy (%) | Deliveries per round | Joules per round |
|---|---:|---|---|---|
| C-FedLAC | 36 | 54.83 / 20.52 / 7.94 | 6.00 / 6.00 / 6.00 | 8.02 / 8.00 / 8.00 |
| PPO-Lagrangian | 36 | 54.82 / 20.60 / 7.96 | 6.00 / 6.00 / 6.00 | 8.00 / 8.01 / 7.99 |
| FedPPO adaptation | 36 | 54.22 / 19.44 / 7.50 | 6.00 / 6.00 / 6.00 | 8.19 / 8.15 / 8.16 |
| Hu adaptation | 36 | 54.74 / 20.14 / 7.51 | 6.00 / 6.00 / 6.00 | 7.72 / 7.90 / 7.80 |
| ELCS proxy | 16 | 52.68 / 11.22 / 4.24 | 5.10 / 2.00 / 2.00 | 6.48 / 2.33 / 2.24 |
| Hermes proxy | 36 | 54.01 / 19.84 / 7.68 | 6.00 / 6.00 / 6.00 | 8.05 / 8.10 / 8.13 |
| FedCS ranking | 15 | 46.35 / 12.98 / 5.09 | 2.88 / 2.88 / 2.88 | 3.33 / 3.33 / 3.33 |
| Oort ranking | 35 | 54.66 / 20.44 / 7.81 | 5.84 / 6.00 / 6.00 | 7.87 / 8.23 / 8.16 |
| Random | 36 | 54.64 / 20.46 / 7.95 | 6.00 / 6.00 / 6.00 | 8.20 / 8.20 / 8.20 |
| Rotation | 36 | 54.71 / 20.54 / 7.90 | 6.00 / 6.00 / 6.00 | 8.21 / 8.21 / 8.21 |
| MaxAge | 36 | 54.75 / 20.64 / 7.95 | 6.00 / 6.00 / 6.00 | 8.19 / 8.19 / 8.19 |
| UniformMenu | 36 | 54.90 / 20.48 / 7.97 | 6.00 / 6.00 / 6.00 | 8.01 / 8.01 / 8.00 |

Counts out of 36 are descriptive. The same 12 radio seeds recur across datasets.

## Exact service reports

| Comparator | Joint | Accuracy | Fairness | Energy | Misses | Deliveries |
|---|---|---|---|---|---|---|
| PPO-Lagrangian | = / = / = | ? / ? / ? | ? / ? / ? | ? / ? / ? | = / = / = | ? / ? / ? |
| FedPPO adaptation | C / C / ? | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| Hu adaptation | C / C / C | C / C / C | C / C / C | ? / ? / ? | = / = / = | B / B / B |
| ELCS proxy | C / C / C | C / C / C | C / C / C | B / B / B | = / = / = | ? / B / B |
| Hermes proxy | C / C / C | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| FedCS ranking | C / C / C | C / C / C | C / C / C | B / B / B | = / = / = | B / B / B |
| Oort ranking | C / = / = | C / C / C | C / C / C | ? / C / C | = / = / = | B / B / B |
| Random | = / = / = | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| Rotation | = / = / = | C / C / C | B / B / B | B / B / B | = / = / = | C / C / C |
| MaxAge | = / = / = | ? / C / C | B / B / B | C / C / C | = / = / = | B / B / B |
| UniformMenu | = / = / = | ? / ? / ? | ? / ? / ? | ? / ? / ? | = / = / = | ? / ? / ? |

| Scheduler | Joint out of 36 | Held-out accuracy (%) | Deliveries per round | Joules per round |
|---|---:|---|---|---|
| C-FedLAC | 36 | 55.25 / 22.70 / 8.79 | 5.95 / 5.93 / 5.93 | 9.54 / 9.58 / 9.55 |
| PPO-Lagrangian | 36 | 55.32 / 22.74 / 8.82 | 5.98 / 5.96 / 5.96 | 9.57 / 9.71 / 9.59 |
| FedPPO adaptation | 9 | 53.21 / 18.12 / 7.24 | 7.00 / 7.00 / 7.00 | 10.22 / 10.14 / 10.19 |
| Hu adaptation | 0 | 54.76 / 20.11 / 7.52 | 7.00 / 7.00 / 7.00 | 9.41 / 9.70 / 9.50 |
| ELCS proxy | 0 | 52.04 / 16.99 / 5.91 | 6.61 / 6.79 / 6.95 | 8.22 / 7.82 / 7.18 |
| Hermes proxy | 0 | 53.41 / 19.26 / 7.76 | 7.00 / 7.00 / 7.00 | 10.01 / 10.16 / 10.16 |
| FedCS ranking | 0 | 53.11 / 17.95 / 6.49 | 7.00 / 7.00 / 7.00 | 7.96 / 7.96 / 7.96 |
| Oort ranking | 24 | 54.35 / 20.43 / 7.78 | 6.68 / 7.00 / 7.00 | 9.56 / 10.24 / 10.18 |
| Random | 36 | 54.62 / 20.60 / 7.94 | 7.00 / 7.00 / 7.00 | 10.23 / 10.23 / 10.23 |
| Rotation | 36 | 54.66 / 20.42 / 7.85 | 5.00 / 5.00 / 5.00 | 6.24 / 6.24 / 6.24 |
| MaxAge | 36 | 54.92 / 20.79 / 8.02 | 7.00 / 7.00 / 7.00 | 10.20 / 10.20 / 10.20 |
| UniformMenu | 36 | 55.37 / 22.65 / 8.81 | 5.92 / 5.93 / 5.93 | 9.54 / 9.54 / 9.57 |

Counts out of 36 are descriptive. The same 12 radio seeds recur across datasets.

## Eight-second deadline

| Comparator | Joint | Accuracy | Fairness | Energy | Misses | Deliveries |
|---|---|---|---|---|---|---|
| PPO-Lagrangian | = / = / = | ? / ? / ? | ? / ? / ? | ? / ? / ? | = / = / = | ? / ? / ? |
| FedPPO adaptation | C / C / C | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| Hu adaptation | C / C / C | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| ELCS proxy | C / C / C | C / C / C | C / C / C | ? / ? / B | = / = / = | ? / ? / ? |
| Hermes proxy | C / C / C | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| FedCS ranking | C / C / C | C / C / C | C / C / C | ? / C / ? | = / = / = | B / B / B |
| Oort ranking | C / C / C | C / C / C | C / C / C | ? / C / C | = / = / = | B / B / B |
| Random | = / = / = | C / C / C | C / C / C | C / C / C | = / = / = | B / B / B |
| Rotation | ? / ? / ? | ? / C / C | B / B / B | B / B / B | = / = / = | C / C / C |
| MaxAge | = / = / = | ? / ? / C | B / B / B | C / C / C | = / = / = | B / B / B |
| UniformMenu | = / = / = | C / ? / ? | ? / ? / ? | ? / ? / ? | = / = / = | ? / ? / ? |

| Scheduler | Joint out of 36 | Held-out accuracy (%) | Deliveries per round | Joules per round |
|---|---:|---|---|---|
| C-FedLAC | 36 | 55.07 / 21.07 / 8.16 | 5.63 / 5.57 / 5.62 | 7.71 / 7.58 / 7.68 |
| PPO-Lagrangian | 36 | 54.88 / 21.05 / 8.16 | 5.61 / 5.60 / 5.61 | 7.69 / 7.62 / 7.66 |
| FedPPO adaptation | 1 | 53.55 / 18.37 / 7.10 | 6.39 / 6.37 / 6.32 | 8.84 / 8.84 / 8.74 |
| Hu adaptation | 0 | 54.21 / 19.51 / 7.17 | 7.00 / 7.00 / 7.00 | 8.36 / 8.37 / 8.36 |
| ELCS proxy | 0 | 44.14 / 14.19 / 4.86 | 4.16 / 4.78 / 4.77 | 4.97 / 5.41 / 4.94 |
| Hermes proxy | 0 | 52.83 / 19.17 / 7.65 | 6.18 / 6.20 / 6.21 | 8.47 / 8.52 / 8.56 |
| FedCS ranking | 0 | 53.11 / 17.95 / 6.49 | 7.00 / 7.00 / 7.00 | 8.03 / 8.03 / 8.03 |
| Oort ranking | 0 | 53.94 / 19.99 / 7.31 | 6.61 / 6.93 / 7.00 | 8.74 / 9.15 / 9.10 |
| Random | 36 | 54.54 / 20.43 / 7.93 | 6.22 / 6.22 / 6.22 | 8.63 / 8.63 / 8.63 |
| Rotation | 30 | 54.66 / 20.42 / 7.85 | 5.00 / 5.00 / 5.00 | 6.29 / 6.29 / 6.29 |
| MaxAge | 36 | 54.95 / 20.62 / 7.92 | 6.18 / 6.18 / 6.18 | 8.55 / 8.55 / 8.55 |
| UniformMenu | 36 | 54.72 / 21.21 / 8.05 | 5.59 / 5.60 / 5.64 | 7.69 / 7.63 / 7.69 |

Counts out of 36 are descriptive. The same 12 radio seeds recur across datasets.

## Battery and service shock

| Comparator | Joint | Accuracy | Fairness | Energy | Misses | Deliveries |
|---|---|---|---|---|---|---|
| PPO-Lagrangian | = / = / = | ? / ? / ? | ? / ? / ? | ? / ? / ? | ? / ? / ? | ? / ? / ? |
| FedPPO adaptation | = / = / = | ? / ? / ? | C / C / C | ? / C / C | ? / ? / ? | B / B / B |
| Hu adaptation | = / = / = | ? / ? / ? | C / C / C | C / C / C | ? / ? / C | B / B / B |
| ELCS proxy | = / = / = | C / C / C | C / C / C | ? / B / ? | ? / ? / ? | ? / ? / ? |
| Hermes proxy | = / = / = | ? / ? / ? | C / C / C | C / C / C | ? / ? / ? | B / B / B |
| FedCS ranking | = / = / = | C / C / C | C / C / C | ? / ? / ? | B / B / B | ? / ? / ? |
| Oort ranking | = / = / = | C / ? / ? | C / C / C | ? / ? / ? | ? / ? / C | ? / ? / ? |
| Random | = / = / = | ? / ? / ? | C / C / C | C / C / C | ? / ? / ? | B / B / B |
| Rotation | = / = / = | ? / ? / ? | B / B / B | ? / ? / ? | B / B / B | ? / ? / ? |
| MaxAge | = / = / = | ? / ? / ? | B / B / B | C / C / C | ? / ? / ? | B / B / B |
| UniformMenu | = / = / = | ? / ? / ? | ? / ? / ? | ? / ? / ? | ? / ? / ? | ? / ? / ? |

| Scheduler | Joint out of 36 | Held-out accuracy (%) | Deliveries per round | Joules per round |
|---|---:|---|---|---|
| C-FedLAC | 0 | 54.20 / 19.56 / 7.58 | 4.21 / 3.99 / 4.25 | 6.63 / 6.31 / 6.65 |
| PPO-Lagrangian | 0 | 54.07 / 19.48 / 7.33 | 4.33 / 3.93 / 4.04 | 6.78 / 6.28 / 6.37 |
| FedPPO adaptation | 0 | 53.35 / 18.87 / 7.31 | 5.46 / 5.61 / 5.67 | 8.06 / 8.32 / 8.48 |
| Hu adaptation | 0 | 54.61 / 19.69 / 7.35 | 5.96 / 5.86 / 5.98 | 8.26 / 8.35 / 8.37 |
| ELCS proxy | 0 | 48.73 / 14.09 / 4.83 | 4.42 / 3.85 / 4.44 | 5.63 / 4.68 / 4.80 |
| Hermes proxy | 0 | 53.39 / 18.72 / 7.61 | 5.76 / 5.74 / 5.75 | 8.55 / 8.54 / 8.58 |
| FedCS ranking | 0 | 50.76 / 16.18 / 5.55 | 5.22 / 5.22 / 5.22 | 6.20 / 6.20 / 6.20 |
| Oort ranking | 0 | 49.79 / 17.12 / 6.68 | 3.79 / 4.00 / 4.26 | 5.65 / 6.21 / 6.55 |
| Random | 0 | 54.59 / 20.36 / 7.87 | 5.72 / 5.72 / 5.72 | 8.60 / 8.60 / 8.60 |
| Rotation | 0 | 54.64 / 20.37 / 7.85 | 4.81 / 4.81 / 4.81 | 6.64 / 6.64 / 6.64 |
| MaxAge | 0 | 54.96 / 20.61 / 7.91 | 5.75 / 5.75 / 5.75 | 8.66 / 8.66 / 8.66 |
| UniformMenu | 0 | 54.34 / 19.35 / 7.56 | 4.41 / 4.01 / 4.24 | 6.90 / 6.32 / 6.62 |

Counts out of 36 are descriptive. The same 12 radio seeds recur across datasets.

## Incompatible traffic budget

| Comparator | Joint | Accuracy | Fairness | Energy | Misses | Deliveries |
|---|---|---|---|---|---|---|
| PPO-Lagrangian | = / = / = | = / = / = | = / = / = | = / = / = | = / = / = | = / = / = |
| FedPPO adaptation | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| Hu adaptation | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| ELCS proxy | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| Hermes proxy | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| FedCS ranking | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| Oort ranking | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| Random | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| Rotation | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| MaxAge | = / = / = | B / B / B | B / B / B | C / C / C | = / = / = | B / B / B |
| UniformMenu | = / = / = | = / = / = | = / = / = | = / = / = | = / = / = | = / = / = |

| Scheduler | Joint out of 36 | Held-out accuracy (%) | Deliveries per round | Joules per round |
|---|---:|---|---|---|
| C-FedLAC | 0 | 10.00 / 1.00 / 0.50 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| PPO-Lagrangian | 0 | 10.00 / 1.00 / 0.50 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| FedPPO adaptation | 0 | 53.60 / 18.49 / 7.06 | 4.00 / 4.00 / 4.00 | 4.60 / 4.63 / 4.62 |
| Hu adaptation | 0 | 53.32 / 17.86 / 6.44 | 4.00 / 4.00 / 4.00 | 4.23 / 4.39 / 4.33 |
| ELCS proxy | 0 | 51.80 / 17.13 / 5.72 | 3.91 / 4.00 / 4.00 | 4.09 / 4.01 / 3.58 |
| Hermes proxy | 0 | 52.37 / 18.05 / 6.96 | 4.00 / 4.00 / 4.00 | 4.61 / 4.61 / 4.62 |
| FedCS ranking | 0 | 51.80 / 16.73 / 6.03 | 4.00 / 4.00 / 4.00 | 3.52 / 3.52 / 3.52 |
| Oort ranking | 0 | 53.68 / 20.15 / 7.61 | 4.00 / 4.00 / 4.00 | 4.53 / 4.64 / 4.61 |
| Random | 0 | 53.97 / 20.09 / 7.61 | 4.00 / 4.00 / 4.00 | 4.61 / 4.61 / 4.61 |
| Rotation | 0 | 54.28 / 20.24 / 7.77 | 4.00 / 4.00 / 4.00 | 4.62 / 4.62 / 4.62 |
| MaxAge | 0 | 54.30 / 20.28 / 7.74 | 4.00 / 4.00 / 4.00 | 4.62 / 4.62 / 4.62 |
| UniformMenu | 0 | 10.00 / 1.00 / 0.50 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |

Counts out of 36 are descriptive. The same 12 radio seeds recur across datasets.

