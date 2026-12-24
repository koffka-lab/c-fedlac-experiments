# Prospective admission and energy experiments

[Study plan fixed before the run](https://github.com/koffka-lab/c-fedlac-experiments/blob/dcabb3a1447beba3a94ae8e9de077f0bc3c960c4/prospective/plan.json) · [Results by comparator](Comparisons.md) · [Primary paired tests](results/paired.csv) · [Study and task means](results/summary.csv) · [First dispatch differences](results/changes.csv) · [All run records](results/runs.zip) · [Service audit](results/audit.json)

## Reproduce

Use the Linux CPU environment under [extended](../extended/README.md) and run from the repository root. The script checks package integrity, reconstructs historical warnings and service schedules, verifies the pinned LTE and 5G input files and audits every new run. No publisher or author files are required. Keep Python assertions enabled.

```bash
bash prospective/run.sh verify
WORKERS=4 bash prospective/run.sh repeat
WORKERS=4 bash prospective/run.sh full
```

Choose one command. The first uses the deposited traces. The repeat adds 129 fresh CNN trajectories using the first of 16 seeds for every arm and task. Full executes all 2,064. Both training commands regenerate the shock prefix ordering and classifier replays. They leave a temporary working copy and download the source images unless you set CFEDLAC_DATA to an absolute directory with the previously verified c10, c100 and tiny NPZ files and matching RGB NPY files. Use CFLAC_RADIO for a local copy of the pinned NUWiNS ZIP. The original source archive is needed even for service verification. Reproduction on a different numerical stack can change fingerprints. WORKERS controls independent processes, each using one CPU thread. A CUDA device is never used.

For the earlier training studies separately run the three commands listed in the root README. A single full prospective command does not rerun historical CNN training. The two additional audit directories give details of the [feasible continuations](../limits/README.md) and the [archived comparisons](../outcomes/README.md).

## Design

- The 16 seeds 33101–33116 determine image partitions, model initialisation and paired channel assignments on CIFAR-10, CIFAR-100 and Tiny ImageNet. For each task and seed there are 22 policies under warm LTE and seven in each of three sensitivity settings. Every model trains from scratch for 100 scheduled rounds. Idle rounds execute no training. The base endpoint requires five mean budgets, at least 500 successful uploads and zero misses. The cap endpoint requires all of these and mean energy at most 3.75 J.
- Warm splits a contiguous random 80% subwindow into 101 successive blocks, retaining the first block for initialisation. Cold uses the same execution blocks but a common first forecast of 4 Mbit/s/MHz. Sample uses 101 consecutive single LTE observations at random offsets. The 5g condition uses previously unused measurements from the 5G arm of the same upstream study. Each task draws 50 distinct runs from 72 LTE or 118 5G runs, without reassignment or wraparound. Forecasts after initialisation use the preceding observation. Observed zero throughput fails the request, charging transmission until the deadline. The forecast has a numerical floor of 1 bit/s/MHz. Rescaling measured throughput to a bandwidth share is a model assumption. Simultaneous cell capacity was not measured.
- Strict imposes the age cap on every nonempty dispatch. Waive removes it on the sole backup. One checks one further slot after a proposed dispatch. Ahead checks the full remaining age horizon. When the remaining horizon would be infeasible, One and Ahead try successive exchanges of a youngest selected client for an oldest available outsider, checking predicted physical costs after each one. If no candidate passes, the existing dispatch remains in place. The proof check exhausts a small instance and compares the fast age test with explicit resets on 5,000 states. The implementation makes no claim of optimality with heterogeneous radio resources.
- Static4 uses the previously calibrated price of four on energy normalized by 3.75. Init4 is a separate unpriced NoDual actor with the equivalent initial feature weight of −16. Feedback adapts the price online. An overridden actor draw leaves the actor weights unchanged for that step. The critic and prices still consume actual outcomes.
- The original paired tests use a single Holm adjustment over all 21 prespecified contrasts. Each test conditions on the discordant pairs for one task. The 95% percentile intervals are descriptive, using the paired bootstrap with seed 8675309 and 20,000 draws. Decisions use exact probabilities. Results for channel sensitivity, other endpoints and pooled totals are descriptive. The same radio seeds recur across tasks. Waive and One are controls, outside the primary family.

## Data dictionary

Each ZIP named for a mode, task and shard contains eight seed groups. Each JSON file records final test results and hashes. Each NPZ stores a policy × 100 × 21 array named trace, with column names in fields. The order follows plan.json. A bit at position i in a mask corresponds to client i. The before field is a mask after the initial proposal and backup check, before any prospective exchanges. Alarm records a rejected future age continuation and swaps records the number of substitutions actually made. A zero swap count in an alarm round means no tested exchange passed. In runs.csv accuracy is a fraction. Summary accuracy and probability differences use percentage units. Energy per delivery uses aggregate expenditure divided by aggregate successful returns. Waits count slots since the last successful return, with zero initially. Maxima include incomplete terminal gaps. The 95th percentile uses NumPy's higher rule over 5,000 client-round observations. All failed uploads retain energy charges.

The service audit reconstructs forecast costs and realized requests from the masks, source records and independent power draws. It tests candidate ordering, alarms, substitutions, ages, battery debits, successes and both endpoints. It cannot validate CNN weight hashes independently of training. Training repeats check held-out scores, model fingerprints and traces directly. Source image and radio records, third-party code, personal files and learned weights are excluded.

To rebuild deposited summaries in a disposable copy after a full run, use the following commands. Verification is the default when the write option is absent.

```bash
python -m prospective.report --jobs ../prospective_jobs --write
python -m prospective.robustness --write
python -m prospective.outages --write
python -m prospective.display --write
python -m prospective.winners --write
```

## Post hoc physical tests

The [service-only calculations](results/outages.csv) keep the same 48 task–seed cases for each unaveraged channel condition. No image model is trained for these schedules. For each round the solver scans clients by descending request age, retaining an addition if the partial set passes the forecast margin, battery and energy tests. It sends six requests or defers, with no per-round age veto. The previous arm uses the prior observation and the current arm sees the realization before deciding. The latter is an offline witness. Both are evaluated on the actual channel. The audit checks the saved masks by recomputing shares and battery histories.

For a total rate v in Mbit/s the largest packet that could finish on its own is max(0, deadline − 0.34188 − computation time) × v / (8 + 0.2v) MB. Reset age in every eligible slot even if every other client uses the whole channel too. This lower bound is valid because a missed request already violates the contract. The program checks it against explicit resets and finds the largest positive breakpoint passing the age limit. This is a necessary ceiling, not a recommended payload. The delay model follows positive throughputs to modelled completion and times out exactly zero throughputs at the deadline. This discontinuity affects the energy and excess delay results.

These diagnostics were added after inspecting the channel sensitivities. No primary test, seed, model or deadline changed.
