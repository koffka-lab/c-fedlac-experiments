"""Read the LTE uplink part of the NUWiNS 5G-MeMU 2022 measurement archive.

Run the module once to download and verify the source before spawning workers.
Optional CFLAC_RADIO selects a local copy of the pinned upstream ZIP file.
No network access is needed for a verified local copy.
"""
import hashlib
import os
import tempfile
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np


REPO = "NUWiNS/sigcomm-5gmemu-5g-mmWave-uplink-data"
COMMIT = "255526a8b067347377016e825090c02ff0fa1315"
URL = f"https://codeload.github.com/{REPO}/zip/{COMMIT}"
LTE_SHA256 = "eec5d2149df56fa2ac9369217c4ba53979d31ea386861edac6f231ebaa3c7272"
CACHE = Path(os.environ.get("CFLAC_RADIO", Path(__file__).resolve().parents[2] /
                            "rtmp" / f"nuwins-{COMMIT}.zip"))


def _files(path):
    # GitHub may change ZIP compression without changing file content.
    # Authenticate the paths and all LTE file bytes independent of packaging.
    files = {}
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        for key in sorted(archive.namelist()):
            name = key.partition("/")[2]
            if not (name.startswith("throughput/") and "/lte/" in name
                    and name.endswith(".list")):
                continue
            if archive.getinfo(key).file_size > 1_000_000 or name in files:
                raise ValueError("Unexpected LTE measurement file")
            value = archive.read(key)
            digest.update(name.encode("ascii") + b"\0" + hashlib.sha256(value).digest())
            files[name] = value
    if digest.hexdigest() != LTE_SHA256 or len(files) != 10:
        raise ValueError(f"LTE file hash mismatch for {path}")
    return files


@lru_cache(maxsize=1)
def traces():
    """Return distinct (source_name, run_number, raw_Mbit_per_s) triplets."""
    if CACHE.exists():
        files = _files(CACHE)
    else:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=CACHE.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with urllib.request.urlopen(URL, timeout=90) as src:
                tmp_path.write_bytes(src.read(8 * 1024 * 1024))
            files = _files(tmp_path)
            tmp_path.replace(CACHE)
        finally:
            tmp_path.unlink(missing_ok=True)

    runs, seen = [], set()
    total = 0
    for name, raw in files.items():
        # LTE files have one line of numeric throughput samples per run.
        lines = [s for s in raw.decode("ascii").splitlines() if s and s[0].isdigit()]
        for i, line in enumerate(lines, start=1):
            total += 1
            v = np.fromstring(line, sep=",", dtype="<f8")
            if len(v) < 100 or not np.all(np.isfinite(v) & (v >= 0)):
                raise ValueError(f"Malformed source {name}, run {i}")
            signature = v.tobytes()
            if signature in seen:
                continue
            seen.add(signature)
            v.setflags(write=False)
            runs.append((name, i, v))
    if (total, len(runs), sum(len(row[2]) for row in runs)) != (73, 72, 73588):
        raise ValueError("Unexpected LTE source counts")
    return tuple(runs)


@lru_cache(maxsize=4)
def _blocks(rounds):
    """Columns are normalized to simulation time, with no future-rate lookahead."""
    if not isinstance(rounds, int) or not 1 <= rounds <= 100:
        raise ValueError("Expected an integer between 1 and 100 rounds")
    block_mbps = np.asarray([[q.mean() for q in np.array_split(v, rounds)]
                             for _, _, v in traces()], dtype=np.float64).T
    if not np.all(block_mbps > 0):
        raise ValueError("An LTE block has no positive throughput")
    # A hypothetical 10 MHz budget represents the entire measured throughput.
    # Therefore x MHz receives x/10 of the observed rate in bits per second.
    return block_mbps * 100_000.


def assignment(seed, clients=50):
    if not 1 <= clients <= len(traces()):
        raise ValueError("Sampling is without replacement")
    return np.random.default_rng(int(seed) + 530000).permutation(len(traces()))[:clients]


def rates(seed, rounds=100, clients=50):
    """Return (rounds, clients) bps per simulated MHz for this paired seed."""
    return _blocks(rounds)[:, assignment(seed, clients)].copy()


if __name__ == "__main__":
    a = rates(7101)
    assert a.shape == (100, 50) and np.unique(assignment(7101)).size == 50
    np.testing.assert_array_equal(a, rates(7101))
    assert not np.array_equal(a, rates(7102))
    print("LTE membership SHA-256", LTE_SHA256)
    print("Distinct runs", len(traces()), "raw points", sum(v.size for _, _, v in traces()))
    print("Mbps per simulated MHz, min/median/max", np.quantile(_blocks(100) / 1e6, [0, .5, 1]))
    print("7101 trace matrix SHA-256", hashlib.sha256(a.astype("<f8").tobytes()).hexdigest())
