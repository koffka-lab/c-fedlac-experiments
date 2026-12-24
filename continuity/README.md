# Uninterrupted mobile LTE experiment

The [pre-execution plan](https://github.com/koffka-lab/c-fedlac-experiments/blob/80ad6445e9802816de11f299277dee006fb6704f/continuity/plan.json) fixes 12 seeds × 3 tasks × 12 methods for the 400-round test. The [18 secondary tests](results/paired.csv) form one Holm family distinct from the earlier 21 primary tests. All 18 have adjusted p = 1. Only 24 of the 432 runs met the base contract, and 12 also met the 3.75 J average limit. The strict age endpoint and the added energy endpoint are different subsets of the base passes. Counts across tasks reuse channels. The 400-round study changes the motion mix, time aggregation and horizon together relative to warm LTE.

## Reproduction

Use the [Linux CPU environment](../extended/README.md) and run the following commands from the repository root, keeping Python assertions enabled. Each command first verifies all file checksums. The verification step needs the pinned NUWiNS measurement ZIP, acquired automatically on first use or available via an absolute path in CFLAC_RADIO. Image archives are not required for verification alone.

```bash
bash continuity/run.sh verify
WORKERS=4 bash continuity/run.sh repeat
WORKERS=4 bash continuity/run.sh full
```

Repeat retrains every arm on the first seed (36 runs). Full retrains all 432. The commands use a new temporary directory and print its location. The optional environment variable CFEDLAC_DATA accepts an absolute path to the prepared classifier and RGB arrays created by prepare.py and extended.images. Otherwise the script obtains and prepares the source images. Use the documented CPU build for exact floating-point comparisons. Different hardware or libraries can affect weight digests.

## What the audit checks

- Each of 12 ZIPs contains three JSON and NPZ pairs keyed by dataset and seed. These contain aggregate performance and final weight hashes, plus the complete 12 × 400 × 21 numerical trace, field names, and 50 pairs of radio source indices and window offsets. Arm order follows the plan. No image or raw radio data are bundled.
- [Run records](results/runs.csv) and [summaries](results/summary.csv) use accuracy and idle time as fractions, energy as J per round, and goodput as returns per round. The pooled J per delivery is total joules divided by total returns. Wait ages reset at each successful upload. The median p95 takes the median across runs of each run's higher 95th percentile over client-rounds.
- [The auditor](audit.py) reconstructs battery and service decisions from the original radio measurements, validates all returns, checks swap prefixes with explicit oldest-first resets and reproduces 172,800 rounds of accounting. It holds the decisions fixed while rescaling both dynamic power terms and rejects any run requesting an unavailable client. The fixed 0.08 J charge is unchanged. These calculations do not predict how a controller would adapt to new powers.
- [The report](report.py) regenerates the summaries and 18 tests, cross-checking the binomial calculation by enumerating all 4,096 sign patterns per test. For a full independent run, it compares all trace entries, window mappings, run metadata and weight hashes. In a scratch copy, `python -m continuity.report --jobs ../mobile_jobs --write` rebuilds the ZIPs and tables from raw output.
- Subsequent service diagnostics explain [failed fallbacks](README_diagnose.md), test an [online substitution](README_repair.md) and construct [feasible schedules](witness_README.md). These exploratory calculations do not train image models. The [5G observation-window sensitivity](../windowcheck/README.md) is also exploratory.
