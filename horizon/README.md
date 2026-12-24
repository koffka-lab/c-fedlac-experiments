# Longer training and calibration

The new analysis examines two questions. Can a mean age requirement still be achieved after a strict admission rule fails? Does a short-run price transfer to a longer training schedule?

## Longer training

The [analysis plan](plan.json) identifies the seeds, metrics and frozen dependencies. We selected a constant price from 0, 2, 4, 6 and 8 for each task. Selection maximised short-run service passes under a 3.75 J mean limit, then mean delivery fairness, then preferred smaller prices. Models for the three intermediate experiments (prices 2, 4 and 8) used a reserved training split at evaluation. The zero and six controls reused existing results, counting no new runs. Only service and fairness were used to make the selection. [The selected price](results/selection.json) was 4 on each task. The design followed the first CNN study and is exploratory.

The five policies use the same 12 fresh seeds across the three tasks, with 400 rounds per run and four successive assignments from the LTE corpus. We scale the service floor to 2,000 returns and carry state across changes in assignment. See [results by seed](results/runs.csv), [summary](results/summary.csv), [paired tests](results/paired.csv) and [physical audit](results/audit.json).

| Method | Original contract /36 | Energy limit alone /36 | Both /36 | CIFAR-10 % | CIFAR-100 % | Tiny ImageNet % | Jain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rotation | 28 | 0 | 0 | 50.52 | 18.35 | 4.54 | 0.997 |
| C-FedLAC | 28 | 17 | 12 | 49.61 | 17.94 | 4.23 | 0.671 |
| Feedback | 29 | 35 | 29 | 49.86 | 17.77 | 3.88 | 0.581 |
| Fixed6 | 25 | 34 | 23 | 46.91 | 15.30 | 4.16 | 0.521 |
| Calibrated | 26 | 34 | 25 | 47.73 | 14.89 | 4.03 | 0.525 |

In the flat results files, joint denotes the intersection, base_joint the original contract, and cap_only the energy requirement regardless of other outcomes. For continuity with the first 100-round driver, raw JSON files inside ZIPs retain the unscaled 500-return check in joint. In those JSON files, base_pass and cap_pass are the 400-round endpoints. The audit recomputes both from round traces. Run-level accuracy and miss frequency are fractions. Differences on accuracy, joint, base_joint and miss use percentage points. Positive differences favour Feedback except for loss, energy and missed rounds. A winner requires a two-sided exact paired sign test and Holm adjustment within each task and outcome. The last column covers all twelve comparisons per outcome. Intervals are pointwise 95% paired bootstrap intervals.

## Age limits and service recovery

The [age audit](../age/summary.json) tests a minimum future age formula against 3,412,332 small state and schedule combinations and records the [onset of violations](../age/events.csv) in 2,088 simulated trajectories. The six [recovery witnesses](../age/recovery.csv) retain the original first eleven rounds, then replace the actor with oldest-first service allowing temporary age excess. They document feasibility on selected cases.

The [fresh LTE comparison](../safety/plan.json) isolates the effect of allowing temporary age excess on the existing fallback. It retains the original six-client proposal, physical guard, oldest-first fallback order, treatment of failed attempts and scoring. Only if the oldest set fails the age test while meeting the other constraints do we consider an exception. We add past age charges, the candidate charge and the theoretical minimum remaining age charges. The system admits the set if that sum stays within 30 for 100 rounds. Future physical feasibility is unknown. See [the two implementations](../safety/trial.py), [run records](../safety/results/runs.csv) and [paired differences](../safety/results/paired.csv).

Across 12 fresh seeds per dataset the ELCS proxy and FedCS greedy implementation each improve from 12 to 35 service passes in 36 cases. Only the ELCS proxy on CIFAR-100 and Tiny ImageNet reaches the 5% threshold for joint attainment after Holm adjustment over the nine comparisons. C-FedLAC has 36 passes under each rule. This tests the shared dispatcher with the selected rankings. The original authors' complete systems have different admission rules.

The safety table uses mean minus strict. Idle, missed-round frequency and accuracy differences use percentage points. Energy and failure frequencies favour smaller values. No statistical conclusions use the pooled totals as independent trials. See also [fallback attribution](../probes/fallback_totals.json), [the sensitivity without proxies](../probes/without_proxies.csv) and [nominal cumulative scores](../score/reward.csv).

## Reproduction

Install the dependencies in the [extension instructions](../extended/README.md). From the project root, run the following on Linux with Python 3.12.16 and CPU PyTorch 2.10.0.

```bash
bash reproduce.sh verify
bash extended/run.sh verify
bash revision.sh verify
```

Replace verify with full for fresh training. Run the scripts sequentially. The last script uses a separate temporary working directory and retrieves the raw inputs from the original sites. The full revision check also replays the six original stalls and their continuations. It reproduces both fresh experiments and compares all generated tables and trace archives with the deposited files. The three scripts cover different experiments. The independent checks share some inputs and simulator functions, and results across software stacks may differ.
