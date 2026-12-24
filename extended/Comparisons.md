# C-FedLAC under measured uplink variation

Read each triple as **CIFAR-10 / CIFAR-100 / Tiny ImageNet**. **R** means the stated reference wins, **B** means the named comparator wins, **=** means all 12 paired observations are identical and **?** means no significant difference after Holm correction. Equal observations do not prove equivalence. A lower value is preferred for energy, misses, idle rounds and mean energy excess. Higher is preferred for the other columns.

The joint counts pool 12 shared seeds on three datasets and are descriptive. A pass requires all five limits, at least 500 successful returns, and zero failed attempts in 100 rounds. Price tests add a mean energy ceiling. Accuracy uses the final held-out split. Read energy alongside deliveries because idling conserves energy.

## CNN on LTE traces

The reference is C-FedLAC. The first eleven contrasts use a single family per dataset and metric. The final five form a separate sensitivity family. See [adjusted tests and pointwise intervals](results/contrasts.csv), [run-level results](results/cnn_runs.csv), [selector documentation](native.md) and [Hu and proxy scope](lit.md).

| Policy | Joint /36 | Accuracy in % | J/round | Returns/round | Fairness | Idle % |
|---|---:|---|---:|---:|---:|---:|
| C-FedLAC | 34 | 38.10 / 7.10 / 1.11 | 3.902 | 5.999 | 0.659 | 0.00 |
| PPO-L | 35 | 38.00 / 6.79 / 1.17 | 3.830 | 6.000 | 0.621 | 0.00 |
| FedPPO source | 35 | 36.99 / 6.92 / 1.07 | 4.500 | 5.996 | 0.880 | 0.06 |
| Hu histogram | 35 | 34.80 / 6.42 / 1.04 | 4.296 | 5.900 | 0.753 | 1.67 |
| ELCS proxy | 9 | 26.01 / 2.81 / 0.62 | 1.339 | 1.994 | 0.215 | 66.75 |
| Hermes proxy | 32 | 34.12 / 6.41 / 0.94 | 4.140 | 5.601 | 0.915 | 6.64 |
| FedCS greedy | 6 | 21.91 / 2.19 / 0.65 | 0.830 | 1.550 | 0.202 | 74.17 |
| Oort source | 35 | 35.49 / 7.25 / 1.07 | 3.939 | 5.895 | 0.815 | 1.75 |
| Random | 31 | 37.72 / 7.12 / 1.04 | 4.455 | 5.994 | 0.948 | 0.08 |
| Rotation | 36 | 39.19 / 7.41 / 1.03 | 4.459 | 5.987 | 0.987 | 0.22 |
| MaxAge | 31 | 39.36 / 7.39 / 1.13 | 4.474 | 5.977 | 0.999 | 0.36 |
| UniformMenu | 35 | 38.10 / 7.17 / 1.09 | 3.870 | 6.000 | 0.641 | 0.00 |
| NoDual | 34 | 38.10 / 7.08 / 1.11 | 3.902 | 5.999 | 0.659 | 0.00 |
| FedPPO adapted | 29 | 37.08 / 6.84 / 1.09 | 4.470 | 5.995 | 0.888 | 0.06 |
| Hu fixed | 9 | 23.16 / 2.42 / 0.73 | 1.438 | 2.094 | 0.248 | 65.08 |
| FedCS rank | 21 | 29.78 / 4.79 / 0.80 | 2.111 | 3.775 | 0.273 | 37.08 |
| Oort rank | 32 | 34.54 / 7.12 / 1.10 | 4.393 | 5.898 | 0.595 | 1.69 |

| Comparator | joint | accuracy | energy | goodput | jain | miss | idle |
|---|---|---|---|---|---|---|---|
| PPO-L | = / = / ? | ? / R / ? | ? / ? / ? | = / = / ? | ? / ? / ? | = / = / ? | = / = / = |
| FedPPO source | ? / = / = | ? / ? / ? | R / R / R | ? / = / ? | ? / B / B | ? / = / = | = / = / ? |
| Hu histogram | ? / = / ? | R / ? / ? | ? / R / R | ? / = / ? | R / B / B | ? / = / ? | ? / = / = |
| ELCS proxy | ? / R / R | R / R / R | ? / B / B | ? / R / R | R / R / R | = / ? / ? | ? / R / R |
| Hermes proxy | ? / ? / ? | R / ? / ? | R / ? / ? | ? / ? / ? | B / B / B | ? / = / ? | ? / ? / ? |
| FedCS greedy | ? / R / R | R / R / R | B / B / B | R / R / R | R / R / R | ? / = / ? | R / R / R |
| Oort source | ? / = / ? | R / ? / ? | ? / R / ? | ? / ? / ? | ? / B / B | ? / = / ? | = / ? / ? |
| Random | ? / ? / ? | ? / ? / ? | R / R / R | ? / ? / ? | B / B / B | ? / ? / ? | = / ? / ? |
| Rotation | ? / = / ? | ? / ? / ? | R / R / R | ? / ? / ? | B / B / B | ? / = / ? | ? / ? / ? |
| MaxAge | ? / ? / ? | ? / ? / ? | R / R / R | ? / ? / ? | B / B / B | ? / ? / ? | ? / ? / ? |
| UniformMenu | = / = / ? | ? / ? / ? | ? / ? / ? | = / = / ? | ? / ? / ? | = / = / ? | = / = / = |
| NoDual | = / = / = | = / ? / = | = / ? / = | = / = / = | = / ? / = | = / = / = | = / = / = |
| FedPPO adapted | ? / ? / ? | ? / ? / ? | R / R / R | ? / ? / ? | B / B / B | ? / ? / ? | = / = / ? |
| Hu fixed | R / R / ? | R / R / R | B / B / B | R / R / R | R / R / R | = / ? / ? | R / R / R |
| FedCS rank | ? / ? / ? | R / ? / R | B / B / B | ? / ? / ? | R / R / R | ? / = / ? | ? / ? / ? |
| Oort rank | = / ? / ? | R / ? / ? | R / R / ? | ? / ? / ? | R / ? / ? | = / ? / ? | ? / = / ? |

## Four oldest clients plus two flexible slots

Exploratory check on the two principal comparators with majority-idle rounds. C-FedLAC is the reference. Each of the three policies uses the reservation. [Paired tests](results/repair_tests.csv).

| Policy | Joint /36 | Accuracy in % | J/round | Returns/round | Fairness | Idle % |
|---|---:|---|---:|---:|---:|---:|
| C-FedLAC | 36 | 39.51 / 7.35 / 1.05 | 4.287 | 5.973 | 0.889 | 0.44 |
| ELCS proxy | 34 | 37.01 / 6.80 / 1.11 | 4.179 | 5.881 | 0.437 | 1.97 |
| FedCS greedy | 34 | 37.59 / 6.69 / 1.08 | 3.742 | 5.765 | 0.462 | 3.92 |

| Comparator | joint | accuracy | energy | goodput | jain | miss | idle |
|---|---|---|---|---|---|---|---|
| ELCS proxy | ? / = / ? | R / ? / ? | ? / ? / B | ? / ? / ? | R / R / R | ? / = / = | ? / ? / ? |
| FedCS greedy | = / = / ? | R / R / ? | B / B / B | ? / ? / ? | R / R / R | = / = / = | ? / ? / ? |

## Flexible workload at 7.5 J per round

The reference is Feedback, which prices the forecast energy directly in each menu probability. The classifier uses fixed descriptors. [Individual runs](results/price_runs.csv).

| Policy | Joint /36 | Accuracy in % | J/round | Returns/round | Fairness | Idle % |
|---|---:|---|---:|---:|---:|---:|
| Feedback | 36 | 54.99 / 21.32 / 8.28 | 7.260 | 5.415 | 0.967 | 0.00 |
| C-FedLAC | 0 | 55.35 / 22.34 / 8.84 | 9.028 | 5.865 | 0.969 | 0.00 |
| NoDual | 0 | 55.35 / 22.34 / 8.84 | 9.028 | 5.865 | 0.969 | 0.00 |
| ScoreOnly | 9 | 55.12 / 21.41 / 8.33 | 7.644 | 5.585 | 0.966 | 0.00 |
| Fixed2 | 7 | 54.97 / 21.70 / 8.41 | 7.789 | 5.576 | 0.966 | 0.00 |
| Fixed6 | 36 | 54.79 / 20.73 / 7.90 | 6.438 | 5.199 | 0.959 | 0.00 |
| Calibrated | 36 | 54.84 / 21.34 / 8.07 | 6.842 | 5.321 | 0.962 | 0.00 |

| Comparator | joint | accuracy | energy | goodput | jain | excess_j |
|---|---|---|---|---|---|---|
| C-FedLAC | R / R / R | ? / B / B | R / R / R | B / B / B | R / B / B | R / R / R |
| NoDual | R / R / R | ? / B / B | R / R / R | B / B / B | R / B / B | R / R / R |
| ScoreOnly | R / R / R | ? / ? / ? | R / R / R | B / B / B | ? / ? / ? | R / R / R |
| Fixed2 | R / R / R | ? / B / ? | R / R / R | B / B / B | ? / ? / ? | R / R / R |
| Fixed6 | = / = / = | ? / R / R | B / B / B | R / R / R | ? / R / R | = / = / = |
| Calibrated | = / = / = | ? / ? / ? | B / B / B | R / ? / R | ? / ? / R | = / = / = |

## Flexible workload at 9 J per round

The reference is Feedback, which prices the forecast energy directly in each menu probability. The classifier uses fixed descriptors. [Individual runs](results/price_runs.csv).

| Policy | Joint /36 | Accuracy in % | J/round | Returns/round | Fairness | Idle % |
|---|---:|---|---:|---:|---:|---:|
| Feedback | 36 | 55.17 / 22.19 / 8.54 | 8.462 | 5.718 | 0.968 | 0.00 |
| C-FedLAC | 16 | 55.35 / 22.34 / 8.84 | 9.028 | 5.865 | 0.969 | 0.00 |
| NoDual | 16 | 55.35 / 22.34 / 8.84 | 9.028 | 5.865 | 0.969 | 0.00 |
| ScoreOnly | 36 | 55.34 / 22.05 / 8.52 | 8.488 | 5.792 | 0.968 | 0.00 |
| Fixed2 | 36 | 55.21 / 21.96 / 8.46 | 7.960 | 5.634 | 0.966 | 0.00 |
| Fixed6 | 36 | 54.51 / 20.99 / 8.08 | 6.643 | 5.276 | 0.960 | 0.00 |
| Calibrated | 35 | 55.13 / 22.00 / 8.44 | 8.264 | 5.696 | 0.966 | 0.00 |

| Comparator | joint | accuracy | energy | goodput | jain | excess_j |
|---|---|---|---|---|---|---|
| C-FedLAC | ? / ? / ? | ? / ? / ? | R / R / R | B / B / B | ? / ? / B | ? / ? / ? |
| NoDual | ? / ? / ? | ? / ? / ? | R / R / R | B / B / B | ? / ? / B | ? / ? / ? |
| ScoreOnly | = / = / = | ? / ? / ? | ? / ? / ? | B / B / B | ? / ? / ? | = / = / = |
| Fixed2 | = / = / = | ? / ? / ? | B / B / B | R / R / R | ? / ? / ? | = / = / = |
| Fixed6 | = / = / = | R / R / R | B / B / B | R / R / R | ? / R / R | = / = / = |
| Calibrated | = / ? / = | ? / ? / ? | ? / ? / B | ? / B / R | ? / ? / R | = / ? / = |

## Flexible workload at 10.5 J per round

The reference is Feedback, which prices the forecast energy directly in each menu probability. The classifier uses fixed descriptors. [Individual runs](results/price_runs.csv).

| Policy | Joint /36 | Accuracy in % | J/round | Returns/round | Fairness | Idle % |
|---|---:|---|---:|---:|---:|---:|
| Feedback | 36 | 55.49 / 22.42 / 8.75 | 8.915 | 5.840 | 0.969 | 0.00 |
| C-FedLAC | 36 | 55.35 / 22.34 / 8.84 | 9.028 | 5.865 | 0.969 | 0.00 |
| NoDual | 36 | 55.35 / 22.34 / 8.84 | 9.028 | 5.865 | 0.969 | 0.00 |
| ScoreOnly | 36 | 55.49 / 22.28 / 8.82 | 8.993 | 5.860 | 0.969 | 0.00 |
| Fixed2 | 36 | 55.19 / 21.85 / 8.61 | 8.135 | 5.668 | 0.967 | 0.00 |
| Fixed6 | 36 | 54.76 / 21.19 / 8.20 | 6.849 | 5.317 | 0.963 | 0.00 |
| Calibrated | 36 | 55.35 / 22.34 / 8.84 | 9.028 | 5.865 | 0.969 | 0.00 |

| Comparator | joint | accuracy | energy | goodput | jain | excess_j |
|---|---|---|---|---|---|---|
| C-FedLAC | = / = / = | ? / ? / ? | ? / R / R | ? / B / ? | ? / ? / ? | = / = / = |
| NoDual | = / = / = | ? / ? / ? | ? / R / R | ? / B / ? | ? / ? / ? | = / = / = |
| ScoreOnly | = / = / = | ? / ? / ? | ? / R / ? | ? / B / ? | ? / ? / ? | = / = / = |
| Fixed2 | = / = / = | ? / R / ? | B / B / B | R / R / R | ? / R / ? | = / = / = |
| Fixed6 | = / = / = | R / R / R | B / B / B | R / R / R | ? / R / R | = / = / = |
| Calibrated | = / = / = | ? / ? / ? | ? / R / R | ? / B / ? | ? / ? / ? | = / = / = |

## Price transfer to CNN and LTE at 3.75 J

The reference is Feedback. The three additional pricing variants use the CNN testbed and the same six-request limit. The original C-FedLAC and NoDual rows are rescored under the new target. [Paired tests](results/transfer_tests.csv).

| Policy | Joint /36 | Accuracy in % | J/round | Returns/round | Fairness | Idle % |
|---|---:|---|---:|---:|---:|---:|
| Feedback | 33 | 38.20 / 6.76 / 1.16 | 3.624 | 6.000 | 0.504 | 0.00 |
| C-FedLAC | 8 | 38.10 / 7.10 / 1.11 | 3.902 | 5.999 | 0.659 | 0.00 |
| NoDual | 8 | 38.10 / 7.08 / 1.11 | 3.902 | 5.999 | 0.659 | 0.00 |
| ScoreOnly | 31 | 38.51 / 6.79 / 1.18 | 3.602 | 5.995 | 0.490 | 0.08 |
| Fixed6 | 33 | 35.86 / 6.59 / 1.14 | 3.253 | 5.607 | 0.431 | 6.56 |

| Comparator | joint | accuracy | energy | goodput | jain | excess_j |
|---|---|---|---|---|---|---|
| C-FedLAC | R / R / R | ? / ? / ? | R / R / R | = / = / ? | B / B / B | R / R / R |
| NoDual | R / R / R | ? / ? / ? | R / R / R | = / = / ? | B / B / B | R / R / R |
| ScoreOnly | = / = / ? | ? / ? / ? | B / ? / ? | ? / = / ? | R / ? / ? | ? / ? / ? |
| Fixed6 | ? / ? / ? | ? / ? / ? | B / B / B | ? / ? / ? | R / R / R | ? / ? / ? |

## Streaming CIFAR-10 with a common resource optimizer

[Design and implementation](lit_direct.md) · [Initial twelve seeds](lit_direct_paired.csv) · [Fresh 24 seeds](lit_direct_fresh_paired.csv) · [Resource controls](lit_paired.csv)

On the fresh seeds ActorOnHu delivered 72.71 updates per run and Hu Algorithm 1 delivered 68.00 (adjusted p = 0.020). Their accuracy and energy contrasts were inconclusive. The adapted selector exceeded the device allowance in 21 of 600 client-seed cases and Hu exceeded it in 10. This comparison uses a different service model.

## Earlier simulator

[Original study with six scenarios, 11 comparators and three ablations](../Comparisons.md). The workloads differ in features, training, transmission and deadline. Comparing the percentages across testbeds cannot isolate a policy effect.
