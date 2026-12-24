# LTE uplink measurements

The experiment replays the LTE subset of the [NUWiNS uplink measurement release](https://github.com/NUWiNS/sigcomm-5gmemu-5g-mmWave-uplink-data/tree/255526a8b067347377016e825090c02ff0fa1315) associated with M. Ghoshal, Z. J. Kong, Q. Xu, Z. Lu, S. Aggarwal, I. Khan, Y. Li, Y. C. Hu and D. Koutsonikolas, [An In-Depth Study of Uplink Performance of 5G mmWave Networks](https://doi.org/10.1145/3538394.3546042), ACM SIGCOMM 5G-MeMU, 2022, pp. 29–35. The LTE measurements are the comparison arm of that study. Its phones sent backlogged TCP traffic. We do not use the 5G, latency or control-message files.

## Acquisition

Run `python extended/radio.py` before starting workers. The default path for a checked copy is `../rtmp/nuwins-255526a8b067347377016e825090c02ff0fa1315.zip` relative to the project directory. For offline use, set `CFLAC_RADIO` to the absolute path of a local copy of the [upstream ZIP](https://codeload.github.com/NUWiNS/sigcomm-5gmemu-5g-mmWave-uplink-data/zip/255526a8b067347377016e825090c02ff0fa1315). The package does not redistribute that archive.

The loader verifies SHA-256 over all ten `throughput/*/lte/*.list` members before parsing. It sorts the paths without the top-level directory, then concatenates each ASCII path, one zero byte and the 32-byte SHA-256 digest of that file's uncompressed bytes. The resulting digest is `eec5d2149df56fa2ac9369217c4ba53979d31ea386861edac6f231ebaa3c7272`. Changing ZIP metadata alone does not affect this check.

## Transformation

The parser reads the numeric line of each LTE run in file order. The sixth run of `walking/lte/away.list` duplicates the fourth. It retains only the first occurrence of each distinct float64 sample stream. Raw zeros remain in the block averages.

| Condition | Distinct traces | Samples per trace | Total samples |
|---|---:|---:|---:|
| Static | 36 | 143–155 | 5,465 |
| Walking | 26 | 508–621 | 14,636 |
| Driving | 10 | 3,636–6,752 | 53,487 |
| Total | 72 | 143–6,752 | 73,588 |

For seed s, NumPy's `default_rng(s + 530000)` permutes the 72 indices. The first 50 indices define the clients in order. A paired comparison reuses this assignment. Call `assignment(s)` to recover the indices into `traces()`. The latter includes the relative filename, ordinal and data for each run. Reuse across seeds means that observed differences are conditional on the available measurement corpus.

For T rounds, `numpy.array_split` partitions each selected series into T contiguous blocks, putting the extra samples into the earliest blocks. At 100 rounds this yields 7,200 block means across the full corpus with minimum, median and maximum 3.6513, 45.5135 and 65.3956 Mbit/s. The CNN scheduler sees the previous block mean for each client. Round one uses a common prior of 4 Mbit/s per simulated MHz. The current block mean q defines the realized full-band service of the 10 MHz model. An allocation of x MHz gives xq/10 Mbit/s. The forecast error affects upload time and its energy cost. The return value of `rates(s, rounds=T)` is T by 50 in bits/s per simulated MHz. For s = 7101 and T = 100, the SHA-256 of its row-major little-endian float64 bytes is `653654a43f29eca6a81c3cc9167441cb05bbe1c5fc9eec0a515e514039714bbf`.

The mapping preserves the ordering of network conditions within each trace. It rescales elapsed time, averages some short outages and combines measurements from different runs. The 10 MHz reference and linear sharing rule are modelling assumptions. Neither the actual spectral efficiency nor the simultaneous rates of 50 co-located clients can be inferred from the release. Battery, processor and latency calculations remain simulated.


## Independent audit

Run `python extended/radio_audit.py --jobs ../cnn_jobs` after training. The optional `--out` argument writes a JSON report. The audit accepts the complete 36-job directory or the single pilot job in isolation. It checks the full grid of keys, trace hashes, proposal feasibility, deterministic backup decisions, upload times, battery use, all five charges, fairness, price updates and joint outcomes. It also attempts to detect 13 separately injected faults. Each altered trace receives a fresh digest, so the hash check alone cannot detect a changed value.

The audit imports the measurement loader and reconstructs the seeded resource variables without the training or simulation modules. It takes the proposed client masks as inputs. It checks validation and test score ranges, without independently computing scores, verifying the original client rankings, or rebuilding learned weights.
