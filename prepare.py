"""Download source archives and create deterministic fixed image embeddings on CPU."""
import os
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from io import BytesIO
from pathlib import Path
import pickle
import tarfile
import time
import urllib.request
import zipfile
import shutil

import numpy as np
from PIL import Image

SOURCES = {
    "c10": ("https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
            "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"),
    "c100": ("https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
             "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"),
    "tiny": ("https://cs231n.stanford.edu/tiny-imagenet-200.zip",
             "6198c8ae015e2b3e007c7841da39ec069199b9aa3bfa943a462022fe5e43c821")
}


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(key, data):
    url, expected = SOURCES[key]
    path = data / url.split("/")[-1]
    if not path.exists():
        part = path.with_suffix(".part")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=120) as src, part.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if sha(part) != expected:
                    raise OSError("incomplete transfer or changed archive")
                part.replace(path)
                break
            except OSError:
                part.unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(3)
    if sha(path) != expected:
        raise ValueError(f"Archive checksum mismatch. Inspect {path} before removing or replacing it.")
    return path


def encode(images):
    # Compute unsigned soft-binned orientation histograms, and two RGB moments.
    n, h, w, _ = images.shape
    x = images.astype(np.float64) / 255.
    gray = 0.299*x[..., 0] + 0.587*x[..., 1] + 0.114*x[..., 2]
    dy, dx = np.gradient(gray, axis=(1, 2))
    mag = np.sqrt(dx**2 + dy**2)
    orient = np.arctan2(dy, dx) * (9. / np.pi)
    lower = np.floor(orient)
    frac = orient - lower
    cell = (np.arange(n)[:, None, None]*16 +
            4*(np.arange(h)[:, None]//(h//4)) + np.arange(w)//(w//4))
    idx = lower.astype(np.int32)
    votes = sum(np.bincount((9*cell + (idx+k) % 9).ravel(),
                            weights=(mag*wt).ravel(), minlength=n*16*9)
                for k, wt in enumerate([1.-frac, frac])).reshape(n, 16, 9)
    # 0.01 per-bin pseudocount keeps low-contrast cells finite.
    votes += 0.01
    hog = np.sqrt(votes / votes.sum(axis=-1, keepdims=True)) - 1./3.
    patches = x.reshape(n, 4, h//4, 4, w//4, 3)
    means = patches.mean(axis=(2, 4)).reshape(n, 16, 3)
    stds = patches.std(axis=(2, 4)).reshape(n, 16, 3)
    feats = np.concatenate((hog, means-0.5, stds-0.13), axis=2).reshape(n, 240)
    return (feats / np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)).astype("<f4")


def cifar(path, key):
    is10 = key == "c10"
    prefix = "cifar-10-batches-py/" if is10 else "cifar-100-python/"
    members = ([f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]
               if is10 else ["train", "test"])
    blocks = {}
    with tarfile.open(path, "r:gz") as tgz:
        for item in tgz:
            if item.name not in [prefix+m for m in members]:
                continue
            # Only the exact pinned University of Toronto files reach this call.
            with tgz.extractfile(item) as f:
                record = pickle.load(f, encoding="bytes")
            im = record[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy()
            y = np.asarray(record[b"labels" if is10 else b"fine_labels"], dtype="<i8")
            blocks[item.name] = (im, y)
    for name in members:
        im, labels = blocks.pop(prefix+name)
        for j in range(0, len(labels), 256):
            yield im[j:j+256], labels[j:j+256]


def tiny(path):
    root = "tiny-imagenet-200/"
    with zipfile.ZipFile(path) as archive:
        wnids = archive.read(root+"wnids.txt").decode().splitlines()
        labels = {name: i for i, name in enumerate(sorted(wnids))}
        anns = archive.read(root+"val/val_annotations.txt").decode().splitlines()
        val = {s.split()[0]: labels[s.split()[1]] for s in anns}
        train = [(p, labels[p.split("/")[2]]) for p in sorted(archive.namelist())
                 if p.startswith(root+"train/") and p.endswith(".JPEG")]
        held = [(root+"val/images/"+name, val[name]) for name in sorted(val)]
        assert len(train) == 100000 and len(held) == 10000
        for split in (train, held):
            for j in range(0, len(split), 96):
                chunk = split[j:j+96]
                yield [archive.read(p) for p, _ in chunk], np.array([y for _, y in chunk], dtype="<i8")


def block(pair):
    images, labels = pair
    if isinstance(images, list):
        decoded = []
        for jpeg in images:
            with Image.open(BytesIO(jpeg)) as image:
                decoded.append(np.asarray(image.convert("RGB")))
        images = np.stack(decoded)
    return encode(images), labels


def build(key, data, workers):
    path = acquire(key, data)
    stream = tiny(path) if key == "tiny" else cifar(path, key)
    ntrain = 100000 if key == "tiny" else 50000
    nclass = {"c10": 10, "c100": 100, "tiny": 200}[key]
    # Ordered map preserves input order independently of worker count.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        features, labels = zip(*pool.map(block, stream))
    x = np.concatenate(features)
    y = np.concatenate(labels)
    assert x.shape == (ntrain + 10000, 240) and np.isfinite(x).all()
    assert np.allclose(np.linalg.norm(x, axis=1), 1., atol=1e-6)
    for part in (y[:ntrain], y[ntrain:]):
        np.testing.assert_array_equal(np.bincount(part), np.full(nclass, len(part)//nclass))
    target = data / (key+".npz")
    with target.with_suffix(".tmp").open("wb") as f:
        np.savez(f, X=x[:ntrain], y=y[:ntrain], T=x[ntrain:], z=y[ntrain:])
    target.with_suffix(".tmp").replace(target)
    print(target.name, sha(target), x.shape, nclass, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent/"data")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        build(dataset, args.data, args.workers)
