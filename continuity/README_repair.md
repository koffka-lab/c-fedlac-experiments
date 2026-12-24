# Causal service replay after a failed fallback

This exploratory analysis follows the [terminal idle diagnostics](README_diagnose.md). It applies one rule throughout the 400 rounds, including every task and assignment regardless of earlier results. Each arm starts from the original initial conditions. All 36 cases for each selector are paired. The same 12 radio assignments recur across tasks.

From the repository root run with NumPy and the same local pinned NUWiNS ZIP used for the uninterrupted LTE study.

```bash
export CFLAC_RADIO=/absolute/path/to/the/NUWiNS.zip
python -B -m continuity.repair
```

Verification is the default. Append `--write` to regenerate [repair.csv](results/repair.csv). Run with assertions enabled. The single-threaded command reads the 12 archived shards and checks the original trace digests. It reconstructs the two original Strict policies and compares every proposal, backup indicator, request, return, miss, maximum delay, service cost and final endpoint against the training logs. It then repeats each schedule from scratch with the revised fallback, checking agreement until the first exchange.

Greedy FedCS uses the original `fedcs_order` function, which depends on forecast rates, client availability, computation times, model size, control time and deadline. MaxAge uses request age and the seeded random tie break. Neither ranking consumes model losses, sample counts, gradients or validation outcomes. This permits a complete service replay without training a neural network. Accuracy after changing the dispatches is unknown.

Strict tries the original proposal, then the six oldest available clients, with ties broken by increasing client index. If both fail the current checks, the repair arm tests each single substitution in the fallback. Try removing clients in reverse fallback order and inserting outsiders from oldest to youngest, with smaller indices first at equal age. Accept the first set meeting the same instantaneous age, deadline, battery and total energy checks with the same 15% service margin. If the six oldest cannot clear the age threshold, no substitution can, so the search skips that slot. All decisions use the preceding observed rates. Only after selection is the next observation used to compute service, deplete batteries, and record returns. Request age resets on a request even when the upload fails. All later decisions use each arm's own evolving state.

Joint indicates the base contract, strict_age further requires no instantaneous age excess even in idle slots, and cap adds the 3.75 J mean energy constraint to the base contract. Returns and misses count individual uploads. Idle and swaps count slots. First gives the first one-based exchange round, zero for none. The five charges are per-round means. Mask_hash is SHA-256 of the 400 pairs of request and successful return masks in row order, each a little-endian signed 64-bit integer.

## Exploratory outcomes

| Ranking and rule | Base passes / 36 | Strict age passes | Cap passes | Deliveries | Failed uploads | Cases with any miss | Slots with a substitution |
|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy FedCS, Strict | 1 | 0 | 0 | 14,150 | 4 | 4 | 0 |
| Greedy FedCS, repair | 7 | 7 | 4 | 42,028 | 20 | 11 | 356 |
| MaxAge, Strict | 0 | 0 | 0 | 30,033 | 27 | 17 | 0 |
| MaxAge, repair | 6 | 6 | 0 | 82,901 | 109 | 30 | 1,204 |

Each ranking gained six base passes and lost none. Serving more clients increased the number of failed uploads as well. Thirty of the 36 modified MaxAge schedules violated the zero-miss requirement. These results describe exploratory replays on the same measurements used to identify the failure mechanism. They carry no additional significance tests.
