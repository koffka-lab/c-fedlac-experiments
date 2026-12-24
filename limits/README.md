# Service feasibility at the first age warning

The audit starts with 2,088 recorded histories from 100-round experiments. It compares request caps at the original warning time, preserving the preceding requests. The 416 histories with a warning form a selected set. Results describe that set and share random seeds across datasets and policies.

## Reproduce the audit

Run these commands from the repository root, using the Python and NumPy versions in the main README. Each command runs serially and checks the archived outputs by default. Do not use Python's optimization flag, which disables assertion checks. The first four commands work without external data.

```bash
python -B -m limits.history
python -B -m limits.report
python -B -m limits.oracle
python -B -m limits.check
```

The following commands repeat training or check service against the original measurements. Prepare the fixed feature files using the main study's data instructions. The program reads the sibling data directory. For the LTE audit, provide the local archive specified by the extended study, either in its normal cache directory or through the environment variable `CFLAC_RADIO`. These commands do not download data.

```bash
python -B -m limits.orders
python -B -m limits.recover
python -B -m limits.service
```

To regenerate the files in a working copy, append `--write` to each producing command, in the order history, orders, recover, service, report and oracle. Run `python -B -m limits.check` last. The scripts only write their own result files. The checker reads those files and verifies the allocation witnesses independently. Raw images, LTE measurements, external selectors and trained weights are excluded from this directory.

## Interpreting the files

| Inputs and outputs | Purpose |
|---|---|
| [warnings.csv](warnings.csv) and [history.json](history.json) | Recomputed warning dates, tests at fixed caps, checks on the prefix and remaining opportunity on the recorded path. The calculation reads the original dispatches and cross-checks all 2,088 histories against the earlier audit. |
| [shock_order.csv](shock_order.csv) | Order of requested clients within each round of the 112 shock prefixes. The last 100 attempts can begin inside a round. The orders script reruns the original policies and checks all archived trace fields. |
| [service.csv](service.csv), [suffixes.csv](suffixes.csv) and [witnesses.json](witnesses.json) | Three continuations per warning, combining the original prefix with newly simulated service. The report rechecks the resulting ages, delivery, credit and traffic using stored masks. The service script additionally replays the physical and battery calculations. |
| [offline.csv](offline.csv) and [allocations.csv](allocations.csv) | All 31 remaining cases with no prior miss. The offline planner sees the current service errors before acting. Each row of the allocation file pairs an ordered list of zero-based client IDs with its bandwidth shares in MHz. Empty lists denote a deferral. |
| [recoveries.csv](recoveries.csv) and [schedules.csv](schedules.csv) | Six classifier-only cases, each with six end-to-end replays, model and trace fingerprints, schedule masks and pass counts. |

Warning dates are one-based. A date of zero means the event is absent. A loss first detected on the completed trajectory has date 101. In the warning table, `peak_6` through `peak_10` are integer numerators of the largest minimum future charge at each cardinality, divided by 400 for the normalized charge. A value above 120 precludes a strict continuation at that cap. The minimum mean numerator uses divisor 40,000. The screen cap combines the single-round traffic and credit limits with the ten-client maximum. It omits all radio, energy and proposal restrictions.

A prefix remains open while it has no earlier missed upload, the minimum mean age is attainable and the best possible delivery count at the original cap is at least 500. The open interval counts decisions starting at the warning and ending before the first failed necessary check on the recorded path. These checks cannot by themselves establish service feasibility.

The service suffixes retain the recorded prefix through the round before the intervention. Strict and mean start at the warning and use the same oldest-available ranking with the original forecast and physical tests. Strict applies the instantaneous age veto. Mean charges age on every round and checks only its final mean. Preceding starts one round earlier, uses the original request and pass counts if that round had a dispatch, and retains the strict veto. Its intervention time is retrospective. At fixed work each suffix tries six clients. Otherwise it tries seven, six and five in order. An unsuccessful search idles. A strict screen can allow a final joint pass with excess age during deferrals.

For each suffix the sent field lists one integer request mask per slot. Bit i identifies client i. The failed field stores each affected one-based round and failed mask separated by a colon. Successes equal the requested mask with these bits cleared. All suffix actions use one step except the first action of a preceding replay when the recorded work differs. These service calculations do not train models or measure accuracy.

Of the 416 prefixes, 91 had already missed an upload. The mean replay supplies 294 feasible continuations. The separate offline schedules cover the remaining 31, using the realized multipliers to compute deadline and battery shares. Their existence is conditional on those exact draws. The result concerns the base service contract throughout, including the three histories from the added energy price study.

In the separate six-case training replays, strict7 through strict10 try the specified count once in round 12 and then seven in subsequent rounds. Ten and nine allow a temporary credit excess. Mean7 uses seven and permits temporary age excess. Earlier reranks round 11 at unchanged work and continues with seven. The scripts verify every original field through the last retained round, the original model and trace fingerprints, and the earlier seven-client mean recovery.
