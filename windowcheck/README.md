# 5G window sensitivity and offline service schedules

This post hoc calculation uses the 16 original 5G assignments, each evaluated at the three model sizes. It changes the mapping from source observations to rounds. No image training, policy inference, network access or new significance test is involved.

From the repository root use Python with NumPy 2.3.5 and the [NUWiNS archive at the specified commit](https://github.com/NUWiNS/sigcomm-5gmemu-5g-mmWave-uplink-data/tree/255526a8b067347377016e825090c02ff0fa1315). The archive is an external input. The script verifies the 5G file digest against [the study protocol](../prospective/plan.json) and reads [the original lower bounds](../prospective/results/outages.csv).

```bash
export CFLAC_RADIO=/absolute/path/to/the/NUWiNS.zip
python -B -m windowcheck.audit
```

The default checks both CSV files byte for byte after reconstructing the bounds, all 1,200 dispatches and service accounts on a single CPU thread. Append `--write` to regenerate both outputs in a working copy. Do not disable Python assertions.

- [bounds.csv](bounds.csv) contains 144 assignment, task and window combinations. For each seed we preserve the prospective ordering of the 50 runs. Raw uses a random 101-sample segment of each run. Partial uses a random contiguous segment of length max(101, floor(0.8 × run length)). Whole uses the complete run. Divide each segment in order into 101 near-equal blocks with the longer ones first, reserving the first for initialisation. The 100 remaining means define rates at ten MHz. These conventions change both the timespan and the averaging.
- The bound resets every client that could finish one step alone in the slot. Excluded means the resulting mean age charge exceeds 0.30. Positive clients counts clients contributing excess age. The driving, walking and static fields are the group sums of ages above eight after subtracting eight and clipping below at zero. Divide their sum by 40,000 to recover the bound. The 800 assignments include 221 driving, 360 walking and 219 stationary runs, with repeated use of source runs across seeds.
- [schedules.csv](schedules.csv) contains two schedules for each of six whole-run cases left open. Each row has 100 integer masks with bit i denoting client i, starting at zero. Joint checks five mean budgets, at least 500 returns and zero misses. Mean age is the normalised charge. Traffic, energy and credit are per-round means. Peak joules are the maximum aggregate expenditure in a round.

For each slot, rank by decreasing current age plus the number of consecutive subsequent ineligible slots up to the given lookahead. Ties favour less required bandwidth, then smaller client index. Use realised rates, one pass and no prediction margin. Scan the ranking, adding clients while the sum of minimum deadline shares stays below 9.9999 MHz. The minimum share in MHz equals 80 times the packet size in MB divided by the product of full-channel Mbit/s and seconds left for upload. Split unused bandwidth up to 9.9999 MHz equally above the minima, deferring unless six fit. Recompute every deadline, battery debit, return and service charge from the masks.

All six schedules with 14 future slots meet the base contract. Three also pass with only current information. Both searches were exploratory and the lookahead was chosen after inspecting the data. The schedules establish existence for the realised model inputs. They use current or future observations unavailable to the training policies. None meets the separate 3.75 J mean cap. Raw measurements are excluded from the package.
