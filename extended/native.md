# Source-level participant selection

The extension runs two upstream training selectors on the same CPU testbed as the other policies. It independently implements the published FedCS greedy procedure. Full system replication would require each paper's original network, data generation, models, resource controls and evaluation procedure.

Run the following from the directory containing the Python subdirectory named **extended**. Use the same environment and numerical dependencies as the rest of the replication package.

~~~bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
python -m extended.native --fetch
python -m unittest -v extended.native_tests
~~~

The fetch command retrieves the two specified source files, verifies their SHA-256 values, then stores them under **~/.cache/cfedlac-sources**. Set **CFEDLAC_SOURCE_CACHE** to change this directory. For offline execution put the two files, named **oort.py** and **ppo.py**, there first and run **python -m extended.native** to check the digests without a download. The experiment loads the pinned external code from this cache only when the corresponding method is created. The repository contains the wrappers and tests. Original code files remain with their upstream licensors.

| Selector | Source and terms | SHA-256 |
|---|---|---|
| OortSource | [SymbioticLab/Oort](https://github.com/SymbioticLab/Oort/blob/05a3aa1677a10f8e621055b1626ef82e73d09759/oort/oort.py) · [Apache 2.0](https://github.com/SymbioticLab/Oort/blob/05a3aa1677a10f8e621055b1626ef82e73d09759/LICENSE) | 9f1cbde67e591a1a13b075212e4417e4dd885969229bcc383152662b59552f7f |
| FedPPOSource | [zzy211/fedppo](https://github.com/zzy211/fedppo/blob/614b01838ff5d7b8af1a6afc4d272dd94cda85e8/src/ppo_server/ppo.py) · [MIT](https://github.com/zzy211/fedppo/blob/614b01838ff5d7b8af1a6afc4d272dd94cda85e8/LICENSE) | 6a1406392ac54df0da215ef0117c277075682dd743364a3d278054fab9d6ded9 |
| FedCSGreedy | [Nishio and Yonetani, Algorithm 3](https://arxiv.org/abs/1804.08333) | Independent implementation in native.py |

## How to interpret the methods

**OortSource.** The loader omits the unrelated test selector and its LP import and uses the original training class. The host supplies a seed in place of the default 233. Initial selection is uniform as in the [upstream client sampler](https://github.com/SymbioticLab/Oort/blob/05a3aa1677a10f8e621055b1626ef82e73d09759/training/helper/clientSampler.py). Each client is registered with initial duration from the common observation and initial utility equal to the smaller of shard size and local batch size. A successful update provides that size times RMS cross-entropy, observed duration and one-based timestamp. There is no imputed feedback for failed dispatches. A fresh uniform draw is used if the number of observed, available clients does not exceed the upstream exploit cut-off index. Exploration, pacing, clipping and penalty parameters use the [upstream defaults](https://github.com/SymbioticLab/Oort/blob/05a3aa1677a10f8e621055b1626ef82e73d09759/training/argParser.py). The internal NumPy state is isolated from other schedulers.

**FedPPOSource.** This invokes the original multi-action sampler, replay buffer and PPO update. It calls the upstream update on rounds 0, 5, 10 and so on, using zero-based indexing, just as in the [upstream driver](https://github.com/zzy211/fedppo/blob/614b01838ff5d7b8af1a6afc4d272dd94cda85e8/src/ppo_remove_main.py). The client-to-population fraction is rounded down by one floating-point step so the upstream loop condition draws exactly the intended number. The source's unconditioned categorical log probabilities are retained when rejected duplicates are resampled. State is global control accuracy followed by last observed local batch accuracies. Stored losses initially equal zero. Each successful proposal earns local accuracy plus global accuracy times its share of the positive loss improvement among successful proposals, using a floor of 0.00001 in nats. A failed or replaced proposal earns zero. Returned substitutes update the recorded statistics without a PPO policy reward. This integration omits the original all-client pretraining and clustering, and avoids giving controllers access to the held-out split. Torch RNG state is saved and restored separately for this policy.

**FedCSGreedy.** The distribution term is constant for a nonempty cohort. Starting at elapsed time zero, the method chooses the least additional time by counting full-bandwidth upload plus any local processing that has not already overlapped other uploads. It admits only if the resulting elapsed time plus control and broadcast is strictly below the deadline. All available clients can report, the common request cap applies and ties use client index. This sequential upload rule defines the proposed order before the shared wireless execution model.

## Verification scope

The tests check Oort selections and pacer values over 100 rounds, FedPPO actions and actor/critic parameters over 15 rounds against direct upstream calls, and the FedCS overlap and strict deadline checks. The direct checks use deterministic inputs with all participants available. They do not reproduce the original papers' complete experiments.

## Independent acquisition and aggregation checks

Two clean downloads of each pinned module produced identical SHA-256 values in the CPU environment. To repeat this check without disturbing the original source cache, use two empty directories.

~~~bash
scratch_one=$(mktemp -d)
scratch_two=$(mktemp -d)
CFEDLAC_SOURCE_CACHE="$scratch_one" python -m extended.native --fetch
CFEDLAC_SOURCE_CACHE="$scratch_two" python -m extended.native --fetch
cmp "$scratch_one/oort.py" "$scratch_two/oort.py"
cmp "$scratch_one/ppo.py" "$scratch_two/ppo.py"
CFEDLAC_SOURCE_CACHE="$scratch_two" python -m unittest -v extended.native_tests
~~~

After preparing the datasets and RGB arrays, run the separate gradient check from the same working directory.

~~~bash
python -m extended.native_gradient
~~~

For each CNN seed and dataset, the check draws six deterministic cohorts of 6, 1, 5, 2, 4 and 3 clients using the common random ranking. It takes 32 real training examples from each returning client. At each step the individual and pooled computations start from identical weights and the same momentum vector. It compares the mean of independently differentiated client losses with the gradient of the pooled batch, then compares the mean of separately updated local models with the pooled update after both incorporate the same server momentum. Each subsequent step uses the pooled state. The comparisons test single-step equivalence at shared starting states. Floating-point summation order can accumulate differences in independently propagated trajectories.

The recorded CPU checks gave these maxima over 72 steps per dataset. The relative gradient error is the Euclidean norm of the difference divided by the Euclidean norm of the mean local gradient. Absolute errors are maximum coordinate differences.

| Dataset | Relative gradient error | Absolute gradient error | Absolute parameter error |
|---|---:|---:|---:|
| CIFAR-10 | 5.447603e-7 | 1.713634e-7 | 2.384186e-7 |
| CIFAR-100 | 6.636076e-7 | 1.098961e-7 | 2.384186e-7 |
| Tiny ImageNet | 7.244068e-7 | 1.061708e-7 | 2.384186e-7 |
