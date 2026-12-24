# Paired outcomes by comparator and task

The service endpoint requires the five mean limits, the minimum delivery volume and zero failed requests. The extra energy test also requires at most 3.75 J per round on average in the CNN studies. Each comparison concerns the stated implementation. ELCS and Hermes are proxies. The original and CNN implementations of several literature methods differ.

## Prospective evaluation

Each entry compares 16 matched seeds under the warm LTE forecast. A win requires a two-sided exact test with Holm correction across the 21 predeclared comparisons. The three tasks share radio seeds. The other forecast, channel and policy comparisons are descriptive.

| Reference | Comparator | Endpoint | Task | Passes | Reference only / other only | Adjusted p | Decision |
|---|---|---|---|---:|---:|---:|---|
| ELCS/ahead | ELCS/strict | joint | CIFAR-10 | 16 / 8 | 8 / 0 | 0.09375 | unresolved |
| ELCS/ahead | ELCS/strict | joint | CIFAR-100 | 15 / 5 | 10 / 0 | 0.037109 | ELCS/ahead |
| ELCS/ahead | ELCS/strict | joint | Tiny ImageNet | 15 / 5 | 10 / 0 | 0.037109 | ELCS/ahead |
| FedCSGreedy/ahead | FedCSGreedy/strict | joint | CIFAR-10 | 16 / 8 | 8 / 0 | 0.09375 | unresolved |
| FedCSGreedy/ahead | FedCSGreedy/strict | joint | CIFAR-100 | 14 / 5 | 9 / 0 | 0.058594 | unresolved |
| FedCSGreedy/ahead | FedCSGreedy/strict | joint | Tiny ImageNet | 12 / 4 | 8 / 0 | 0.09375 | unresolved |
| C-FedLAC/ahead | C-FedLAC/strict | joint | CIFAR-10 | 16 / 16 | 0 / 0 | 1 | unresolved |
| C-FedLAC/ahead | C-FedLAC/strict | joint | CIFAR-100 | 16 / 16 | 0 / 0 | 1 | unresolved |
| C-FedLAC/ahead | C-FedLAC/strict | joint | Tiny ImageNet | 16 / 16 | 0 / 0 | 1 | unresolved |
| Feedback/strict | C-FedLAC/strict | cap | CIFAR-10 | 11 / 0 | 11 / 0 | 0.020508 | Feedback/strict |
| Feedback/strict | C-FedLAC/strict | cap | CIFAR-100 | 12 / 2 | 10 / 0 | 0.037109 | Feedback/strict |
| Feedback/strict | C-FedLAC/strict | cap | Tiny ImageNet | 11 / 2 | 9 / 0 | 0.058594 | unresolved |
| Feedback/strict | NoDual/strict | cap | CIFAR-10 | 11 / 0 | 11 / 0 | 0.020508 | Feedback/strict |
| Feedback/strict | NoDual/strict | cap | CIFAR-100 | 12 / 2 | 10 / 0 | 0.037109 | Feedback/strict |
| Feedback/strict | NoDual/strict | cap | Tiny ImageNet | 11 / 2 | 9 / 0 | 0.058594 | unresolved |
| Feedback/strict | Static4/strict | cap | CIFAR-10 | 11 / 10 | 2 / 1 | 1 | unresolved |
| Feedback/strict | Static4/strict | cap | CIFAR-100 | 12 / 10 | 3 / 1 | 1 | unresolved |
| Feedback/strict | Static4/strict | cap | Tiny ImageNet | 11 / 11 | 1 / 1 | 1 | unresolved |
| Feedback/strict | Fixed6/strict | cap | CIFAR-10 | 11 / 9 | 2 / 0 | 1 | unresolved |
| Feedback/strict | Fixed6/strict | cap | CIFAR-100 | 12 / 12 | 1 / 1 | 1 | unresolved |
| Feedback/strict | Fixed6/strict | cap | Tiny ImageNet | 11 / 13 | 0 / 2 | 1 | unresolved |

## Prospective operating points

The counts are out of 48 task–seed cases. Mean joules per delivery is total energy divided by total deliveries. The wait is the maximum time since a successful update over all clients and rounds. The clock starts at zero. Overlapping conditions can account for a failure.

| Channel | Method and rule | Base | With cap | Failed uploads | J per delivery | Jain | Longest wait | CIFAR-10 % | CIFAR-100 % | Tiny % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| warm | ELCS/strict | 18 | 1 | 0 | 0.6989 | 0.249 | 100 | 27.79 | 3.14 | 0.80 |
| warm | ELCS/one | 21 | 1 | 0 | 0.6979 | 0.265 | 100 | 28.89 | 3.42 | 0.86 |
| warm | ELCS/ahead | 46 | 2 | 0 | 0.7005 | 0.385 | 87 | 36.77 | 6.30 | 1.19 |
| warm | ELCS/waive | 48 | 3 | 0 | 0.6997 | 0.386 | 25 | 36.82 | 6.46 | 1.24 |
| warm | FedCSGreedy/strict | 17 | 13 | 0 | 0.5872 | 0.229 | 100 | 28.49 | 3.28 | 0.78 |
| warm | FedCSGreedy/one | 31 | 24 | 2 | 0.6011 | 0.313 | 100 | 33.14 | 5.39 | 1.05 |
| warm | FedCSGreedy/ahead | 42 | 33 | 2 | 0.6037 | 0.355 | 93 | 37.67 | 6.24 | 1.22 |
| warm | FedCSGreedy/waive | 48 | 37 | 0 | 0.6052 | 0.361 | 24 | 37.84 | 6.39 | 1.26 |
| warm | C-FedLAC/strict | 48 | 4 | 0 | 0.6593 | 0.605 | 43 | 39.10 | 6.58 | 1.22 |
| warm | C-FedLAC/one | 48 | 4 | 0 | 0.6593 | 0.605 | 43 | 39.10 | 6.58 | 1.22 |
| warm | C-FedLAC/ahead | 48 | 4 | 0 | 0.6593 | 0.605 | 43 | 39.10 | 6.58 | 1.22 |
| warm | C-FedLAC/waive | 48 | 4 | 0 | 0.6593 | 0.605 | 43 | 39.10 | 6.58 | 1.22 |
| warm | Feedback/strict | 46 | 34 | 0 | 0.6164 | 0.458 | 97 | 38.46 | 6.30 | 1.13 |
| warm | Static4/strict | 42 | 31 | 1 | 0.6058 | 0.408 | 100 | 36.07 | 6.08 | 1.15 |
| warm | Init4/strict | 42 | 31 | 1 | 0.6058 | 0.408 | 100 | 36.07 | 6.08 | 1.15 |
| warm | Fixed6/strict | 43 | 34 | 0 | 0.6015 | 0.391 | 100 | 33.92 | 6.22 | 1.17 |
| warm | NoDual/strict | 48 | 4 | 0 | 0.6593 | 0.605 | 43 | 39.10 | 6.58 | 1.22 |
| warm | MaxAge/strict | 46 | 0 | 2 | 0.7601 | 0.999 | 16 | 40.44 | 7.26 | 1.14 |
| warm | Random/strict | 46 | 0 | 0 | 0.7608 | 0.945 | 96 | 38.36 | 6.87 | 1.14 |
| warm | Rotation/strict | 48 | 0 | 0 | 0.7604 | 0.986 | 19 | 39.84 | 7.15 | 1.11 |
| warm | Feedback/ahead | 46 | 34 | 0 | 0.6164 | 0.458 | 97 | 38.46 | 6.30 | 1.13 |
| warm | Static4/ahead | 46 | 35 | 1 | 0.6061 | 0.427 | 89 | 38.52 | 6.34 | 1.18 |
| cold | ELCS/strict | 14 | 0 | 2 | 0.6994 | 0.238 | 100 | 26.27 | 2.85 | 0.80 |
| cold | ELCS/ahead | 42 | 0 | 2 | 0.7022 | 0.380 | 87 | 36.92 | 6.09 | 1.16 |
| cold | FedCSGreedy/strict | 19 | 14 | 0 | 0.5896 | 0.235 | 100 | 28.25 | 3.53 | 0.82 |
| cold | FedCSGreedy/ahead | 41 | 31 | 2 | 0.6048 | 0.356 | 93 | 37.31 | 6.33 | 1.20 |
| cold | C-FedLAC/strict | 47 | 7 | 1 | 0.6589 | 0.603 | 39 | 38.90 | 6.52 | 1.28 |
| cold | Feedback/strict | 45 | 35 | 0 | 0.6164 | 0.459 | 97 | 38.60 | 6.29 | 1.13 |
| cold | Static4/strict | 39 | 30 | 1 | 0.6048 | 0.397 | 100 | 33.62 | 5.97 | 1.11 |
| sample | ELCS/strict | 14 | 1 | 0 | 0.6912 | 0.232 | 100 | 26.24 | 2.80 | 0.77 |
| sample | ELCS/ahead | 40 | 2 | 1 | 0.6980 | 0.379 | 78 | 36.06 | 6.24 | 1.22 |
| sample | FedCSGreedy/strict | 24 | 21 | 0 | 0.5921 | 0.269 | 100 | 30.56 | 4.34 | 0.92 |
| sample | FedCSGreedy/ahead | 42 | 32 | 0 | 0.6058 | 0.357 | 77 | 36.69 | 6.16 | 1.18 |
| sample | C-FedLAC/strict | 46 | 4 | 1 | 0.6630 | 0.616 | 80 | 39.35 | 6.24 | 1.24 |
| sample | Feedback/strict | 45 | 32 | 0 | 0.6188 | 0.461 | 93 | 39.02 | 6.35 | 1.10 |
| sample | Static4/strict | 42 | 33 | 0 | 0.6088 | 0.422 | 100 | 37.50 | 6.35 | 1.13 |
| 5g | ELCS/strict | 0 | 0 | 5 | 0.6613 | 0.150 | 100 | 17.58 | 1.55 | 0.55 |
| 5g | ELCS/ahead | 0 | 0 | 5 | 0.6626 | 0.154 | 100 | 17.72 | 1.57 | 0.55 |
| 5g | FedCSGreedy/strict | 0 | 0 | 3 | 0.4939 | 0.141 | 100 | 16.79 | 1.37 | 0.56 |
| 5g | FedCSGreedy/ahead | 0 | 0 | 3 | 0.5000 | 0.149 | 100 | 17.10 | 1.43 | 0.57 |
| 5g | C-FedLAC/strict | 0 | 0 | 4 | 0.5427 | 0.202 | 100 | 17.59 | 1.44 | 0.60 |
| 5g | Feedback/strict | 0 | 0 | 4 | 0.5423 | 0.201 | 100 | 17.73 | 1.44 | 0.60 |
| 5g | Static4/strict | 0 | 0 | 4 | 0.5281 | 0.185 | 100 | 17.65 | 1.53 | 0.58 |

## Historical comparisons with a common across-task correction

Each cell contains three decisions in CIFAR-10, CIFAR-100 and Tiny ImageNet order. **R** indicates the reference won, **B** indicates the named baseline won and **?** means the test was inconclusive, including identical values. A dash means the metric was not tested. Lower energy, misses, test loss, idleness and average budget excess are preferred. All other reported outcomes favour larger values. Energy can fall when a policy stops serving clients.

Use the [adjusted contrasts](../outcomes/adjusted.csv) for point estimates, discordant counts, raw probabilities and alternative correction scopes. Historical decisions below use p_tasks for all tasks and comparators in each study family for that metric. For flexible price budgets we use p_series to span all three limits as well. The CNN primary and sensitivity families are separate. The age intervention uses one family per metric. No comparison treats shared radio seeds across tasks as independent replicates.

### LTE • primary

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss | idle |
|---|---|---|---|---|---|---|---|---|
| C-FedLAC | ELCS | ??? | RRR | RRR | ?BB | ??R | ??? | ??R |
| C-FedLAC | FedCSGreedy | ??? | RRR | RRR | BBB | ??R | ??? | ??R |
| C-FedLAC | FedPPOSource | ??? | ??? | ?BB | RRR | ??? | ??? | ??? |
| C-FedLAC | Hermes | ??? | R?? | BBB | R?? | ??? | ??? | ??? |
| C-FedLAC | HuStream | ??? | R?? | ?BB | ?RR | ??? | ??? | ??? |
| C-FedLAC | MaxAge | ??? | ??? | BBB | RRR | ??? | ??? | ??? |
| C-FedLAC | OortSource | ??? | R?? | ?BB | ?R? | ??? | ??? | ??? |
| C-FedLAC | PPO-L | ??? | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | Random | ??? | ??? | BBB | RRR | ??? | ??? | ??? |
| C-FedLAC | Rotation | ??? | ??? | BBB | RRR | ??? | ??? | ??? |
| C-FedLAC | UniformMenu | ??? | ??? | ??? | ??? | ??? | ??? | ??? |

### LTE • sensitivity

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss | idle |
|---|---|---|---|---|---|---|---|---|
| C-FedLAC | FedCS | ??? | R?? | RRR | BBB | ??? | ??? | ??? |
| C-FedLAC | FedPPO | ??? | ??? | BBB | RRR | ??? | ??? | ??? |
| C-FedLAC | Hu | ?R? | RRR | RRR | BBB | ?R? | ??? | ?R? |
| C-FedLAC | NoDual | ??? | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | Oort | ??? | R?? | R?? | RR? | ??? | ??? | ??? |

### nominal • ablations

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | NoAge | RRR | RRR | RRR | BBB | RRR | ??? |
| C-FedLAC | NoDual | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | NoGuard | ??? | ?BB | ?BB | RRR | BBB | ??? |

### nominal • main

| Reference | Comparator | joint | accuracy | score | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|---|
| C-FedLAC | ELCS | RRR | RRR | ?BB | RRR | ?BB | ?BB | ??? |
| C-FedLAC | FedCS | RRR | RRR | BBB | RRR | BBB | BBB | ??? |
| C-FedLAC | FedPPO | RR? | RRR | BBB | RRR | RRR | BBB | ??? |
| C-FedLAC | Hermes | RRR | RRR | BBB | RRR | RRR | BBB | ??? |
| C-FedLAC | Hu | RRR | ?RR | BBB | RRR | ?RR | BBB | ??? |
| C-FedLAC | MaxAge | ??? | ?RR | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | Oort | R?? | RRR | BBB | RRR | ?RR | ?BB | ??? |
| C-FedLAC | PPO-L | ??? | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | Random | ??? | ?RR | BBB | ?RR | RRR | BBB | ??? |
| C-FedLAC | Rotation | ??? | ?RR | ?RR | BBB | BBB | RRR | ??? |
| C-FedLAC | UniformMenu | ??? | ??? | ??? | ??? | ?B? | ??? | ??? |

### matched • ablations

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | NoAge | RRR | RRR | RRR | BBB | RRR | ??? |
| C-FedLAC | NoDual | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | NoGuard | ??? | ??? | ??? | ??? | ??? | ??? |

### matched • main

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | ELCS | ??? | ?RR | RRR | BBB | ??? | ??? |
| C-FedLAC | FedCS | ??? | RRR | RRR | BBB | ??? | ??? |
| C-FedLAC | FedPPO | ??? | ??R | RRR | ??R | ??? | ??? |
| C-FedLAC | Hermes | ??? | R?? | RRR | ?RR | ??? | ??? |
| C-FedLAC | Hu | ??? | ??R | RRR | B?? | ??? | ??? |
| C-FedLAC | MaxAge | ??? | ??? | BBB | RRR | ??? | ??? |
| C-FedLAC | Oort | ??? | ??? | RRR | ?RR | ??? | ??? |
| C-FedLAC | PPO-L | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | Random | ??? | ??? | ?RR | RRR | ??? | ??? |
| C-FedLAC | Rotation | ??? | ??? | BBB | RRR | ??? | ??? |
| C-FedLAC | UniformMenu | ??? | ??? | ??? | ??? | ??? | ??? |

### repair • repair

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss | idle |
|---|---|---|---|---|---|---|---|---|
| C-FedLAC | ELCS | ??? | R?? | RRR | ??B | ??? | ??? | ??? |
| C-FedLAC | FedCSGreedy | ??? | RR? | RRR | BBB | ??? | ??? | ??? |

### age • age

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss | idle |
|---|---|---|---|---|---|---|---|---|
| C-FedLAC-mean | C-FedLAC-strict | ??? | ??? | ??? | ??? | ??? | ??? | ??? |
| ELCS-mean | ELCS-strict | ?RR | ?RR | ?RR | ?BB | ?RR | ??? | ?RR |
| FedCSGreedy-mean | FedCSGreedy-strict | ??? | ??? | R?R | B?B | R?R | ??? | R?R |

### transfer • transfer

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss | excess_j |
|---|---|---|---|---|---|---|---|---|
| Feedback | C-FedLAC | ??R | ??? | BBB | RRR | ??? | ??? | RRR |
| Feedback | Fixed6 | ??? | ??? | RRR | BBB | ??? | ??? | ??? |
| Feedback | NoDual | ??R | ??? | BBB | RRR | ??? | ??? | RRR |
| Feedback | ScoreOnly | ??? | ??? | R?? | ??? | ??? | ??? | ??? |

### long • 400 rounds

| Reference | Comparator | joint | base_joint | accuracy | jain | energy | goodput | miss | testloss |
|---|---|---|---|---|---|---|---|---|---|
| Feedback | C-FedLAC | ??? | ??? | ??? | BBB | RRR | ??? | ??? | ??? |
| Feedback | Calibrated | ??? | ??? | ??? | ?R? | ?B? | ??? | ??? | ??? |
| Feedback | Fixed6 | ??? | ??? | ??? | ?RR | ?B? | ??? | ??? | ??? |
| Feedback | Rotation | RR? | ??? | ??B | BBB | RRR | ??? | ??? | ??? |

### budget7.5 • pressure

| Reference | Comparator | joint | accuracy | jain | energy | goodput | excess_j | passes |
|---|---|---|---|---|---|---|---|---|
| Feedback | C-FedLAC | RRR | ?B? | ??? | RRR | BBB | RRR | BBB |
| Feedback | Calibrated | ??? | ??? | ??? | B?B | ??R | ??? | RRR |
| Feedback | Fixed2 | ??? | ??? | ??? | RRR | BBB | ??? | ?BB |
| Feedback | Fixed6 | ??? | ??? | ??? | BBB | RRR | ??? | RRR |
| Feedback | NoDual | RRR | ?B? | ??? | RRR | BBB | RRR | BBB |
| Feedback | ScoreOnly | ??? | ??? | ??? | RRR | BBB | ??? | ??? |

### budget9.0 • pressure

| Reference | Comparator | joint | accuracy | jain | energy | goodput | excess_j | passes |
|---|---|---|---|---|---|---|---|---|
| Feedback | C-FedLAC | ??? | ??? | ??? | RRR | BBB | ??? | BBB |
| Feedback | Calibrated | ??? | ??? | ??R | ??B | ??R | ??? | ??R |
| Feedback | Fixed2 | ??? | ??? | ??? | BBB | ?R? | ??? | RRR |
| Feedback | Fixed6 | ??? | RRR | ??? | BBB | RRR | ??? | RRR |
| Feedback | NoDual | ??? | ??? | ??? | RRR | BBB | ??? | BBB |
| Feedback | ScoreOnly | ??? | ??? | ??? | ??? | ??B | ??? | ??? |

### budget10.5 • pressure

| Reference | Comparator | joint | accuracy | jain | energy | goodput | excess_j | passes |
|---|---|---|---|---|---|---|---|---|
| Feedback | C-FedLAC | ??? | ??? | ??? | ?R? | ??? | ??? | ?B? |
| Feedback | Calibrated | ??? | ??? | ??? | ?R? | ??? | ??? | ?B? |
| Feedback | Fixed2 | ??? | ?R? | ??? | BBB | RRR | ??? | RRR |
| Feedback | Fixed6 | ??? | ?RR | ?R? | BBB | RRR | ??? | RRR |
| Feedback | NoDual | ??? | ??? | ??? | ?R? | ??? | ??? | ?B? |
| Feedback | ScoreOnly | ??? | ??? | ??? | ??? | ??? | ??? | ??? |

### tight • ablations

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | NoAge | RRR | RRR | RRR | BBB | RRR | ??? |
| C-FedLAC | NoDual | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | NoGuard | RRR | ??? | RRR | RRR | RRR | RRR |

### tight • main

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | ELCS | RRR | RRR | RRR | ??B | ??? | ??? |
| C-FedLAC | FedCS | RRR | RRR | RRR | ??? | BBB | ??? |
| C-FedLAC | FedPPO | RRR | RRR | RRR | RRR | BBB | ??? |
| C-FedLAC | Hermes | RRR | RRR | RRR | RRR | BBB | ??? |
| C-FedLAC | Hu | RRR | RRR | RRR | RRR | BBB | ??? |
| C-FedLAC | MaxAge | ??? | ??R | BBB | RRR | BBB | ??? |
| C-FedLAC | Oort | RRR | RRR | RRR | ?RR | ?BB | ??? |
| C-FedLAC | PPO-L | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | Random | ??? | RR? | RRR | RRR | BBB | ??? |
| C-FedLAC | Rotation | ??? | ?RR | BBB | BBB | RRR | ??? |
| C-FedLAC | UniformMenu | ??? | ??? | ??? | ??? | ??? | ??? |

### shock • ablations

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | NoAge | ??? | RRR | RRR | BBB | RRR | BBB |
| C-FedLAC | NoDual | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | NoGuard | ??? | ?BB | ??? | RRR | BBB | RRR |

### shock • main

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | ELCS | ??? | RRR | RRR | ??? | ??? | ??? |
| C-FedLAC | FedCS | ??? | ?RR | RRR | ??? | ??? | BBB |
| C-FedLAC | FedPPO | ??? | ??? | RRR | ?RR | ?BB | ??? |
| C-FedLAC | Hermes | ??? | ??? | RRR | RRR | BBB | ??? |
| C-FedLAC | Hu | ??? | ??? | RRR | ?RR | BBB | ??? |
| C-FedLAC | MaxAge | ??? | ??? | BBB | RRR | BBB | ??? |
| C-FedLAC | Oort | ??? | R?? | RRR | ??? | ??? | ??R |
| C-FedLAC | PPO-L | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | Random | ??? | ??? | RRR | RRR | BBB | ??? |
| C-FedLAC | Rotation | ??? | ??? | BBB | ??? | ??? | B?B |
| C-FedLAC | UniformMenu | ??? | ??? | ??? | ??? | ??? | ??? |

### overload • ablations

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | NoAge | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | NoDual | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | NoGuard | ??? | BBB | BBB | RRR | BBB | ??? |

### overload • main

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | ELCS | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | FedCS | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | FedPPO | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | Hermes | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | Hu | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | MaxAge | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | Oort | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | PPO-L | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | Random | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | Rotation | ??? | BBB | BBB | RRR | BBB | ??? |
| C-FedLAC | UniformMenu | ??? | ??? | ??? | ??? | ??? | ??? |

### exact • ablations

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | NoAge | RRR | RRR | RRR | BBB | RRR | ??? |
| C-FedLAC | NoDual | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | NoGuard | ??? | ??? | ??? | RRR | BBB | ??? |

### exact • main

| Reference | Comparator | joint | accuracy | jain | energy | goodput | miss |
|---|---|---|---|---|---|---|---|
| C-FedLAC | ELCS | RRR | RRR | RRR | BBB | ?BB | ??? |
| C-FedLAC | FedCS | RRR | RRR | RRR | BBB | BBB | ??? |
| C-FedLAC | FedPPO | RR? | RRR | RRR | RRR | BBB | ??? |
| C-FedLAC | Hermes | RRR | RRR | RRR | ?RR | BBB | ??? |
| C-FedLAC | Hu | RRR | ?RR | RRR | ??? | BBB | ??? |
| C-FedLAC | MaxAge | ??? | ?RR | BBB | RRR | BBB | ??? |
| C-FedLAC | Oort | R?? | RRR | RRR | ?RR | ?BB | ??? |
| C-FedLAC | PPO-L | ??? | ??? | ??? | ??? | ??? | ??? |
| C-FedLAC | Random | ??? | RRR | RRR | RRR | BBB | ??? |
| C-FedLAC | Rotation | ??? | ?RR | BBB | BBB | RRR | ??? |
| C-FedLAC | UniformMenu | ??? | ??? | ??? | ??? | ??? | ??? |
