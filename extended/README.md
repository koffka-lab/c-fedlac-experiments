# Training from pixels, replaying measured uplinks and testing price feedback

Read [the comparison tables](Comparisons.md) for outcomes by dataset and metric. The [original release](https://github.com/koffka-lab/c-fedlac-experiments/tree/9fb3a89810b5c9d99c441f44a0525ffa9df2b261) contains the earlier simulator. The [longer study](../horizon/README.md) tests transfer to 400 rounds.

## What the experiments establish

| Study | New trajectories | Comparison and interpretation |
|---|---:|---|
| CNN with LTE uplink replay | 612 | 17 policies × 3 datasets × 12 seeds. C-FedLAC passes 34/36 joint service tests. Rotation passes 36/36. C-FedLAC has 10 significant accuracy wins against the 11 primary alternatives in 33 dataset comparisons. |
| Four reserved slots | 108 | 3 policies × 36 cases. Giving each policy four oldest-client slots reduces idling. Three of six accuracy wins against the ELCS proxy and FedCS greedy remain significant. |
| Added 3.75 J mean limit in CNN runs | 108 | Three new policies plus two rescored controls. Feedback and Fixed6 each pass 33/36, ScoreOnly passes 31/36 and C-FedLAC and NoDual each pass 8/36. |
| Flexible workload with fixed features | 504 | 14 training trajectories per case. The two unmodified controls are each evaluated at three ceilings using the same trajectory. |
| Constant-price calibration | 216 | 108 development runs and 108 held-out evaluations. Choice uses service and deliveries on development seeds. |
| Streaming CIFAR-10 under Hu's resource model | 96 | Three policies on 12 seeds, one further policy on those seeds and two policies on 24 independent seeds. The fresh comparison favours the adapted actor for deliveries. Accuracy and energy differences are inconclusive. |
| Total | 1,644 | 158,640 training rounds excluding repeats, pilots and rescoring. The first five rows have 100 rounds per run and the streaming study has 40. |

The LTE experiment trains a small convolutional network on 16 × 16 RGB images and replays 72 measured traces. Processing, battery and shared radio resources are modelled. See the [radio protocol](radio.md) and [selector provenance](native.md). Oort and FedPPO use upstream selector code in the common simulator. FedCS and Hu use independent implementations of the stated procedures. ELCS and Hermes are proxies. See [the implementation boundaries](lit.md) before generalising a comparison to an original system.

## Read the results

* The [main contrasts](results/contrasts.csv) and [run records](results/cnn_runs.csv) separate primary and sensitivity comparisons. Every 36-case total describes 12 paired seeds on each of three tasks. Holm corrections use the specified comparison family for each dataset and outcome. An inconclusive comparison does not demonstrate equivalence.
* In the run records, accuracy is a fraction, goodput counts on-time returns per round, energy is in joules per round and Jain's index measures delivery fairness. For the LTE study, joint attainment requires all five mean limits, at least 500 returns and no failed dispatch in 100 rounds. The price experiments also enforce the stated mean energy ceiling. The comparison tables give accuracy in percent.
* [Reservation tests](results/repair_tests.csv) probe the influence of idle rounds. [Energy-transfer tests](results/transfer_tests.csv) use Feedback as the reference. Direct pricing reduces energy and changes selection. A constant price can match joint attainment and the original dual terms show little independent effect.
* [Streaming design](lit_direct.md) and [fresh paired outcomes](lit_direct_fresh_paired.csv) report a different service model. Keep the 24 fresh seeds separate from the [exploratory twelve](lit_direct_paired.csv). ActorOnHu is an adapted selector. Its results cannot be combined with the LTE pass counts.

## Reproduce on CPU

Run from the repository root with Python 3.12.16 on Linux. Use absolute paths for cache overrides. The two verification commands below check the initial package and this extension, respectively.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
bash reproduce.sh verify
bash extended/run.sh verify
```

The extension downloads two pinned upstream Python modules and the LTE archive on first use. The [selector loader](native.py) checks the SHA-256 values before execution. Set `CFEDLAC_SOURCE_CACHE` to a directory with the pinned oort.py and ppo.py files or `CFLAC_RADIO` to the measurement ZIP to reuse local copies. Verification unpacks the per-run archives into a temporary directory, reconstructs radio service and checks inference. It regenerates result files, tables, comparison text and vector figures and compares them against the archive.

For fresh input acquisition and training, allow several GB of free disk and internet access to the original data sources. These two commands rebuild the initial experiments and the extension in separate temporary directories. Each prints its working path.

```bash
WORKERS=5 bash reproduce.sh full
WORKERS=5 bash extended/run.sh full
```

The [repeated-run checks](Verification.json) record comparisons of the original CPU runs with a second execution. The [radio audit](radio_audit.json) checks 61,200 rounds conditional on dispatches and detects all 13 deliberate corruptions. The [gradient check](gradient_check.json) measures numerical agreement over 216 trials. The [price audit](price_audit.json) repeats probability calculations and calibration. These checks establish reproducibility on the tested software stack. Other CPU libraries, JPEG decoders or plotting versions can change bytes and floating-point results.
