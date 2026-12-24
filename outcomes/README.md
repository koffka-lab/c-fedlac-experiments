# Service histories and sensitivity analyses

From the replication root run `python -B outcomes/audit.py` to check the archived results without downloading data, running a selector or training an image network. Use the project's Python, NumPy and pandas versions. The script limits numerical workers to one thread. Run without Python optimisation so the validation assertions execute. The existing top-level `outcomes.py` is a separate script.

- `python -B outcomes/audit.py --write` regenerates the CSV, JSON and table fragments in this directory using the supplied 72-row source catalogue.
- `python -B outcomes/audit.py --radio` also checks that catalogue and every assignment against the pinned local LTE archive via `extended/radio.py`. Prepare the archive as in `extended/radio.md` or point `CFLAC_RADIO` to a local copy. The audit never downloads the archive. Adding `--write` regenerates the catalogue too.

The analysis uses 5,292 scored rows drawn from the original synthetic grid (3,240), initial CNN replay (612), four-place reservation (108), flexible price comparison (756), short CNN price comparison (180), long evaluation (180) and backup-rule intervention (216). Rows reuse some physical histories. In particular, 72 short price controls come from the original CNN replay and the flexible reference arms are rescored at three budgets. Development runs are excluded. Additional experiments conducted after these archived studies are outside this analysis.

## Service accounting

`cases.csv` reconstructs request and return masks from the archived trajectories, checks per-round counts, failed dispatches, age charges and terminal Jain indices, and recomputes joint eligibility. Flags ending in `_fail` may overlap. The field `energy_fail` uses the added allowance where applicable and the original mean limit otherwise. The two age clocks count rounds since the last request or return, respectively, with zero at the start. Per-run 95th percentiles are empirical inverse CDFs over client–round pairs, including zeroes. Maxima include leading and trailing intervals. The maximum observed gap in a run may be censored at the horizon.

`service.csv` aggregates each setting over 36 dataset–seed cases. The `pass` rows describe only joint passes and are omitted when none pass. Energy per return is total expenditure divided by total returns. Idle rounds have zero energy, discarded attempts retain their recorded charges and a ratio without any delivery is blank. A per-policy conditional summary need not refer to the same seeds as a different policy's conditional summary. The separate paired subset in `diagnostics.json` retains only seed–task pairs where both methods meet base service.

`lost.csv` gives one row per missed LTE upload within each study. Client indices are zero-based. Ordinals, rounds, 100-round segments and blocks are one-based. The audit uses the assignment procedure from `extended/radio.py` and the identifier catalogue `sources.csv`, which contains no throughput measurements. The seed increments by one million for each reassignment. The two columns ending in `ignore_boundary` in the service files remove boundary misses only from the zero-miss test. They preserve the original realised history, energy and counts. Use this sensitivity for the LTE studies only. A changed forecast would require a new simulation.

## Paired tests and scope

`adjusted.csv` covers 2,592 archived contrasts from the primary and ablation tables, the original LTE study and sensitivity arms, the reservation and backup experiments, the three flexible budgets, the short and long CNN price tests and the nominal score comparison. Its binary tests include 393 joint contrasts and 12 additional base comparisons in the long trial. The script independently reconstructs those paired counts and verifies their two-sided conditional binomial probabilities. Continuous outcomes use the original unadjusted sign-flip probabilities. The script recomputes the original Holm adjustments and compares them with the archive. `joint.csv` is the 393-row joint subset. `both`, `ref_only`, `alt_only` and `neither` count the four possible paired outcomes. Means retain the original reporting scale, including percentages for joint attainment.

Every enlarged scope starts with raw probabilities. No procedure pools seeds across tasks. Holm allows dependent tests. The following columns describe exploratory sensitivity to test-family choice.

| Column | Scope |
| --- | --- |
| `p_holm` | Original reported adjustment |
| `p_task` | One task, outcome, setting and comparison family |
| `p_tasks` | All three tasks within one outcome, setting and comparison family |
| `p_series` | Also combines six synthetic scenarios or three flexible budgets when applicable |
| `p_all_metrics` | All archived outcomes within the series and comparison family |
| `p_all_arms` | All tasks and arms for a setting and outcome, including sensitivity arms |
| `p_short_long` | All 24 CNN price joint contrasts over both evaluation horizons |
| `p_price` | All 78 joint contrasts in those two studies and the flexible price grid |
| `p_principal` | 324 joint comparisons, excluding 54 synthetic ablations and 15 LTE sensitivity contrasts |
| `p_archive` | All 393 joint comparisons |

A 12-pair two-sided sign test has minimum probability 1/2,048. Consequently the largest families cannot yield a rejection at 5% even under complete directional agreement. The original backup experiment already adjusted across nine comparisons. The additional per-task column for that study is descriptive only. No correction addresses data-dependent endpoint selection.

## Manuscript files

The audit generates the two table fragments. `diagnostics.json` contains failure counts by source and block, paired energy summaries, the first-warning checks from `age/events.csv` and rejection counts by family.
