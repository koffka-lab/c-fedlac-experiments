# Why did service stop on the uninterrupted LTE windows?

This exploratory service audit reads the 12 archived ZIP shards and the same external NUWiNS measurement archive as the training study. It requires Python, NumPy and the repository's LTE reader. Run it offline from the repository root with the local archive already in the standard cache or use the environment variable shown below.

```bash
export CFLAC_RADIO=/absolute/path/to/the/NUWiNS.zip
python -B -m continuity.diagnose
```

The command checks the trace hashes and reproduces [diagnose.csv](results/diagnose.csv) on one CPU thread. Use `--loose ../mobile_jobs` to check all 36 pairs of JSON and NPZ files from a separate training run instead. Append `--write` in a working copy to regenerate the CSV. Leave Python assertions enabled. The script reads the saved trace offsets and replays the actual uploads, battery debits and ages without importing the training controller.

## Reading the 432 rows

- The unit is one task, radio assignment and policy. Radio assignments recur across tasks and policies. Joint indicates a pass of the base endpoint, age_fail a mean age charge above 0.30 and low_returns fewer than 2,000 returns. Failures can overlap.
- Misses counts unsuccessful uploads. Outage counts requests at zero rate. Late_positive counts requests at positive rate missing the three-second deadline. Battery_short counts realised requests exceeding the remaining battery. Unavailable_clients counts distinct clients below 0.5 J before at least one decision. These differ from forecast vetoes, which can prevent a request entirely.
- Idle counts all empty slots. Terminal_idle counts consecutive empty slots ending at round 400, including a possible single idle round. A positive value places the start at 401 minus terminal_idle. Terminal_veto lists every failed forecast check on the oldest available fallback in that slot, or none if there was no such stretch. Battery denotes an individual reserve violation, energy a combined reserve above 15 J. Forecast checks apply the original 15% margin. Waive omits the fallback age check.
- First_block is the first one-based slot in which resetting even the six greatest ages would leave the instantaneous normalised age charge above 0.30. Zero means no such slot. For policies retaining the instantaneous veto, every six-client set then fails, idling increases every age, and the block persists. Waive can continue to dispatch in this state.
- Alternative tests all one-client replacements in the fallback at the start of the terminal stretch, retaining the current policy's age rule. We order available clients by decreasing age and increasing client index. Try dropping fallback members from last to first in this order, testing outsiders from first to last. A one indicates that a set passed all immediate forecast checks. Swap_complete records whether the first such set delivered all six under the actual next rates with the same inverse-forecast bandwidth allocation. Zero also covers cases without a candidate.

## Interpretation

Of 408 base failures, 366 exceeded mean age, 332 fell short on returns and 120 missed at least one upload. Of 187 missed uploads, 185 were late at positive rates and two encountered zero throughput. None exceeded the remaining battery. A battery constraint can still prevent dispatch.

Among 347 failed runs retaining the age veto, 327 ended with an idle stretch. At the start of these stretches, 261 fallback sets exceeded the forecast deadline, 70 violated an individual battery reserve, 64 exceeded the combined energy limit and 79 failed the age check. These counts overlap. In 324 stretches the age test ruled out every six-client set within zero to seven slots of onset. A single substitution passed the immediate checks in 220 cases and delivered all six updates in 218. In the 26 failed Waive runs ending idle, 20 first encountered a battery veto and six a deadline veto at the start of that stretch.

The choice of slot uses the recorded future. This one-slot check neither evaluates a complete alternative trajectory nor establishes a causal effect on accuracy or contract attainment. The comparisons are descriptive and outside the secondary test family.
