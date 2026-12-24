# Mobile LTE service feasibility and observation delay

Run `python -B -m continuity.witness` from the repository root in the replication
environment with the pinned NUWiNS archive available to `extended.radio`.
The command generates the masks in memory, independently reconstructs shares,
times and debits from them and checks both CSV files. Use `--write` to refresh
the CSV files. Leave Python assertions enabled. No image data or model training
is needed.

These are exploratory service diagnostics on the 36 existing mobile cases.
They are outside the planned hypothesis tests. The three tasks share 12 seeds.
The current-rate witness tests existence under flexible bandwidth allocation
and observation of the realized rate before dispatch. It makes no accuracy
claim and does not establish feasibility for the controllers in the main
experiment. Their equal predicted upload times are not imposed here.

## Construction

Use the 400-slot windows, client CPU durations, transmit and compute powers
and starting batteries from the mobile audit. Set the rate input to the
current realized rate for `witness.csv`. For both modes in
`witness_lagged.csv` use the preceding measurement, floored at 1 bit/s/MHz.
The initial observation precedes the first slot. The lagged variants receive
no current rate information for selection or allocation. All schedules are
executed on the actual current rate.

Idle every sixth slot, counting from one. In other slots, let P be the decimal
MB payload, c the compute duration, h = 0.34188 + P/5 and u = 8e6 P / rate.
The minimum share in MHz is u / ((3 − h)/m − c), with m = 1 except in
`lagged15`, which uses 1.15. Zero input rate gives an infinite requirement.
The margin inflates the planned compute and transmission times only.

Rank in descending order of pre-dispatch age minus 15 times estimated joules
at an equal 10/6 MHz share. The estimate is 0.08 + compute power × c +
transmit power × 0.6u. Break ties by smaller minimum share and then by
smaller client index. The weight was selected after exploratory checks of
10, 13, 15, 18 and 21 on a 0.333 MB current-rate probe and was fixed before
the lagged replays. Append a client if the cumulative minimum share stays
below 9.9999 MHz. Stop at six and split the residual up to 9.9999 MHz equally
on top of the six minima. Idle if the scan ends with fewer than six.

## Independent service replay

Each CSV row contains a space-separated sequence of 400 decimal masks. Bit i
selects client i, indexed from zero. Replay decodes the masks without using
the ranking, recomputes shares from the indicated rate information and
evaluates each request at its realized rate. A zero actual rate triggers the
simulator's timeout charge and an unsuccessful return. All requests passed
the 0.5 J availability threshold and had sufficient battery for their debit.
Dispatch resets the experimental age even when the upload fails. The G field
is a separate normalized lower bound based on successful-return ages, granting
each client the full 10 MHz simultaneously and ignoring energy. The two age
definitions agree on zero-miss schedules.

The joint flag requires all five mean limits, zero missed uploads and at least
2,000 successful returns. The cap and strict_age flags each require joint
attainment plus mean energy at most 3.75 J and maximum slot age cost at most
0.30, respectively. The lagged CSV also gives standalone flags for the five
means, return floor, stricter energy and slot age limits. Misses count failed
requests, while failed_rounds counts slots with any failed request.

| Rate input | Joint by task (C10, C100, Tiny) | Returns / requested | Misses | Cases meeting return floor |
| --- | --- | --- | --- | --- |
| Current | 12, 12, 12 | 72,144 / 72,144 | 0 | 36 |
| Lagged | 1, 2, 1 | 71,998 / 72,144 | 146 | 21 |
| Lagged with 15% time margin | 2, 2, 1 | 72,001 / 72,102 | 101 | 25 |

All 36 cases in each mode met the five means, tighter energy limit and slot
age limit considered separately. The time margin introduced seven additional
idle slots across six Tiny cases. One of them had 1,998 returns and no
missed requests. Changing the observation affects both the selected clients
and the allocation, so this comparison does not isolate either mechanism.
