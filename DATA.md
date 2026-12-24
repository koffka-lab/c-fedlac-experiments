# Data preparation and integrity

Run from the directory that contains `prepare.py` with Python 3.12, NumPy and Pillow. The recorded builds used Python 3.12.16, NumPy 2.3.5, Pillow 13.0.0 and libjpeg-turbo 3.2.0. Fetching the three archives requires internet access. Allow 2 GB of spare disk space for one copy of the sources and features.

```sh
python prepare.py --workers 4 --data ../data
```

For an offline build, place the three archives listed below in the nominated directory first. The script downloads missing archives, verifies their SHA-256 digests before decoding, then writes one NPZ per dataset. A checksum mismatch stops processing. The source files and features are omitted from this repository. Follow the source providers' terms when downloading or using the datasets.

| Source archive | SHA-256 |
|---|---|
| [cifar-10-python.tar.gz](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz) | `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce` |
| [cifar-100-python.tar.gz](https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz) | `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7` |
| [tiny-imagenet-200.zip](https://cs231n.stanford.edu/tiny-imagenet-200.zip) | `6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821` |

## Stored arrays

Each NPZ contains train features `X`, train labels `y`, held-out features `T` and held-out labels `z`. Features use 240 little-endian float32 coordinates per row. Labels are zero-based little-endian int64 vectors. CIFAR-10 uses training batches 1–5 in order. CIFAR-100 retains the original row order and fine labels. Tiny ImageNet uses lexicographically sorted WordNet IDs, sorted training paths and sorted validation filenames. Validation labels come from `val_annotations.txt`. The unlabelled test images are excluded.

| File | Classes | Train | Held out | SHA-256 of NPZ |
|---|---:|---:|---:|---|
| c10.npz | 10 | 50,000 | 10,000 | `17fc46c9601eb899e26b64b806952d859ce63488859a7bebbb4e301a1514b6d7` |
| c100.npz | 100 | 50,000 | 10,000 | `6c11fe525b42f4d9e3d32a7f7d068b463e252d7957724022f54d9398ac438424` |
| tiny.npz | 200 | 100,000 | 10,000 | `4578fb7fa728240f2fdd9356d9b939dc960658e86ea9fdf2fedd5205e66b584c` |

A different JPEG decoder, numerical library or archive writer may change the derived bytes. Verify source checksums first. For a second local build, use a fresh directory.

```sh
python prepare.py --workers 1 --data ../data_retest
for d in c10 c100 tiny; do cmp ../data/$d.npz ../data_retest/$d.npz || exit 1; done
```

## Features

Convert images to RGB at native resolution and divide channel values by 255. Compute pixel differences on luminance (weights 0.299, 0.587 and 0.114 for RGB), using centred interior differences and first-order one-sided differences at the image boundaries. In each of the 16 equal rectangular cells, distribute gradient magnitudes linearly between the two nearest of nine orientation bin centres at multiples of 20 degrees, modulo 180 degrees. Add 0.01 to each vote sum, divide by the cell total, take the square root and subtract one third. Append the three channel means minus 0.5 and the three population standard deviations minus 0.13. Concatenate the cells in row-major order, divide by the vector norm and store as float32. No transform parameters are estimated across images.

## Cross-split audit

The official splits are preserved, including exact overlaps. The following check counts each held-out row with an identical training vector once. The label-match column counts identical vectors that also have a matching class in the training split.

```sh
python - <<'PY'
import numpy as np
for name in ["c10","c100","tiny"]:
    with np.load("../data/"+name+".npz", allow_pickle=False) as a:
        X,y,T,z = [a[k] for k in ["X","y","T","z"]]
    rows = {row.tobytes() for row in X}
    pairs = {(row.tobytes(),int(label)) for row,label in zip(X,y)}
    print(name,sum(row.tobytes() in rows for row in T),
          sum((row.tobytes(),int(label)) in pairs for row,label in zip(T,z)))
PY
```

| Dataset | Exact matches | Label matches | Max change in full-split accuracy if excluded |
|---|---:|---:|---:|
| CIFAR-10 | 0 | 0 | 0 pp |
| CIFAR-100 | 10 | 4 | 0.10 pp |
| Tiny ImageNet | 7 | 0 | 0.07 pp |

For a fixed classifier, its full accuracy is a convex combination of retained and removed accuracy, with removed weight equal to the excluded fraction. Each accuracy lies in [0,1], giving the stated bounds. A difference between two classifiers can shift by up to twice those bounds. These calculations cover exact feature matches only.

## Sources

- A. Krizhevsky, [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), University of Toronto, 2009. [Dataset page](https://www.cs.toronto.edu/~kriz/cifar.html).
- Y. Le and X. Yang, [Tiny ImageNet Visual Recognition Challenge](https://cs231n.stanford.edu/reports/2015/pdfs/yle_project.pdf), Stanford University, 2015.
