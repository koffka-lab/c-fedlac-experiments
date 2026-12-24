# Direct selector comparison using Hu's resource optimizer

This exploratory, paired extension to [the streaming CIFAR-10 experiment](lit.md) holds the clock, radio, energy and local learning procedures fixed. The earlier three trajectories per seed remain unchanged. The new selector is called ActorOnHu. This tests transfer of C-FedLAC's selector into Hu's setting. Neither the original C-FedLAC service contract nor a native author implementation is being evaluated here.

## Reproduction

From the manuscript directory after preparing the 16 × 16 RGB data and the preceding Hu study, run the following command.

```bash
python -m extended.lit_direct --verify
```

The script uses one CPU worker, one PyTorch thread and fixed random seeds. Without `--verify` it writes `lit_direct_runs.csv`, `lit_direct_rounds.csv` and `lit_direct_paired.csv`. With that argument, it compares the regenerated files byte for byte. Before writing any new data the program checks the SHA-256 digests in [the analysis plan](lit_direct_plan.json). For the Hu control, the shared driver has to reproduce all fields of all 480 prior round records and 12 run summaries exactly, including the trained model fingerprints. The 12 new trajectories use the same exogenous data, initial parameters, fading, device capacities and minibatch draws. Queue balances then evolve according to each policy's own requests and actual costs.

## Adaptation

The experiment fixes 25 clients, three requests and one local step. Eligibility and all resource decisions follow the preceding Hu experiment. The adapted selector receives the large-scale gain, processor cap and power cap when ranking clients. It sees no current small-scale fading. Its feedback consists of the outcomes, energy consumption, and losses calculated on the returned minibatches. Hu instead uses the label summaries defined in its importance metric. Neither selector receives the final test labels or scores as control inputs. We charge neither telemetry nor server inference to the simulated devices.

The actor uses one three-client prefix for each of the original four ranking functions. For the cyclic priority, take a permutation from a separate generator seeded by the trial seed plus 99,000 and advance a three-position window modulo 25 by three positions each round. Rank only those eligible under the shared CPU rule. All clients have equal numbers of arrived samples. Age resets on request, the count increases on delivery and the most recent pre-step batch loss, divided by ln(10), starts at one. Speed uses 8 divided by the sum of minimum computation time at the maximum clock and forecast transmission time from Hu Eq. (16). Candidate features retain the four means, fixed count and pass coordinates, forecast energy divided by the sum of 25 one-joule allowances, maximum forecast duration at the chosen clock divided by 10 seconds and post-request exposure. Candidate sets may overlap or coincide. The original one-round five-budget filter is replaced by common eligibility and transmission pruning. Age is a feature only, with no paper-specific admission veto.

The original `Actor.step` in `experiment.py` updates nine policy coefficients, the scalar critic and projected multipliers. The five service charges are replaced by one energy ratio per client and the target remains 0.8 of each allowance. The action draw uses a separate generator seeded by the trial seed plus 80,000. Equal-weight SGD uses the same step size 0.03 in both arms. All 50,000 training examples belong to client streams, so the immediate reward uses the mean cross-entropy decrease on delivered minibatches from just before to just after that round's update. It is a training gain and may be optimistic as a measure of generalization. The clipped gain has scale 15 and range [−1,1]. The reward adds 0.08 per delivery, subtracts 0.5 for any missing return and 0.02 per joule. When nothing arrives the gain is zero. All reward and price coefficients were fixed before evaluating the new arm. Held-out accuracy is measured once after the last round.

## Inference

The study reuses the 12 seeds from the previous comparison after seeing its results. The direct comparison is exploratory. The contrast is ActorOnHu minus HuAlgorithm1. Higher accuracy and total deliveries, and lower energy, are preferred. The three tests enumerate all 4,096 signs of the paired differences in the mean, assuming sign symmetry and independent seeds. Holm adjustment covers the three outcomes, with a second adjustment including the six previous tests as a sensitivity analysis. Pointwise 95% percentile intervals use 20,000 seed resamples. Neither interval multiplicity nor researcher choices before freezing this extension are covered by these intervals. The two systems optimize different internal criteria, so a lead on a particular metric cannot establish general superiority.

## Independent seeds

The replication script pins the previous design and implementation with SHA-256. After the initial 12-seed contrast, [the follow-up plan](lit_direct_fresh_plan.json) fixed 24 disjoint seeds from 18301 to 18324, identical methods and three new paired tests. This checks sensitivity to simulation seeds and sample allocation on the same CIFAR-10 population. It does not provide external validation on new images. The 24-seed estimates are kept separate from the exploratory estimates.

```bash
python -m extended.lit_direct_fresh --verify
python -m extended.lit_direct_check
```

The first command regenerates all 48 trajectories and compares the three files with prefix `lit_direct_fresh_`. For each test it splits the 24 paired differences into halves, forms all 4,096 signed sums of each half and counts extreme pairwise sums in 64-row blocks. This enumerates all 16,777,216 sign configurations exactly. Holm adjustment applies to the three endpoints within the 24-seed experiment. We keep the original paired bootstrap procedure. The second command checks the trial and round tables, rewards, outcomes and labels without training. It independently computes the sign-flip probabilities by sorted tail counts and verifies the three- and nine-test corrections where applicable.

In the fresh study the delivery advantage was significant after correction, while the earlier accuracy finding did not replicate at the 5% level. The actor and Hu policies exceeded the per-device mean allowance in 21 and 10 of 600 client-seed cases. These are descriptive counts with shared radio conditions within seed. In seeds 18306 and 18319, fewer than three devices qualified for optimized clocks in every round, invoking the maximum-clock fallback throughout. The same fallback occurred once in seed 18310 and never in the original twelve seeds. These regimes account for most of the change in overall energy. We retained all runs.
