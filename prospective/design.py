"""Data adapters and prospective substitution filter, with no access to future rates."""
import hashlib, json, zipfile
from functools import lru_cache
from pathlib import Path
import numpy as np
from extended import radio
from extended.pressure import Pricing
P = json.loads(Path('prospective/plan.json').read_text())
Pricing.target = P['budget']


@lru_cache(maxsize=1)
def heldout():
    rows, seen, digest = [], set(), hashlib.sha256()
    radio.traces()  # ensure the pinned upstream archive has been fetched
    with zipfile.ZipFile(radio.CACHE) as z:
        for name in sorted(z.namelist()):
            n = name.partition('/')[2]
            if n.startswith('throughput/') and '/5g/' in n and n.endswith('.list'):
                raw = z.read(name)
                digest.update(n.encode()+b'\0'+hashlib.sha256(raw).digest())
                for line in raw.decode().splitlines():
                    if not line or not line[0].isdigit():
                        continue
                    a = np.fromstring(line, sep=',', dtype='<f8')
                    assert len(a) >= 101 and np.isfinite(a).all() and a.min() >= 0
                    if a.tobytes() not in seen:
                        rows.append(a)
                        seen.add(a.tobytes())
    assert len(rows) == 118 and digest.hexdigest() == P['heldout_digest']
    assert not any(v.tobytes() in seen for _, _, v in radio.traces())
    return rows


def windows(mode, seed):
    bank = heldout() if mode=='5g' else [v for _,_,v in radio.traces()]
    rng = np.random.default_rng(seed+740000)
    picks = rng.permutation(len(bank))[:50]
    buf = []
    for i in picks:
        v = bank[i]
        length = len(v)*4//5 if mode in ('warm','cold') else 101
        assert length>=101
        start = rng.integers(len(v)-length+1)
        w = v[start:start+length]
        buf.append(w if length==101 else [b.mean() for b in np.array_split(w,101)])
    raw = np.array(buf,dtype=float).T * 1e5
    return raw[1:], np.full(50,4e6) if mode=='cold' else raw[0]


class Actor(Pricing):
    def __init__(self, name, seed):
        super().__init__({'Static4':'Fixed2','Init4':'NoDual'}.get(name,name),seed)
        if name=='Static4':
            self.price=4.
        if name=='Init4':
            self.theta[6]=-15*4/P['budget']


def viable(a, steps):
    # 50 clients, six resets per slot. The reset ranks never exceed age eight.
    # Other clients are the smallest 50-6j original ages plus j.
    b = np.sort(a)
    for j in range(1,min(steps,8)+1):
        if np.maximum(0,b[:50-6*j]+j-8).sum()>120:
            return False
    return True


def protect(ids, age, available, steps, legal):
    if not len(ids) or not steps:
        return ids,0,0
    a=age+1
    a[ids]=0
    if viable(a,steps):
        return ids,0,0
    pool=available.copy()
    pool[ids]=False
    outside=np.flatnonzero(pool)
    outside=outside[np.lexsort((outside,-age[outside]))]
    idx=np.lexsort((ids,age[ids]))
    z=ids.copy()
    for r,(i,j) in enumerate(zip(idx,outside),1):
        if age[j]<=age[ids[i]]:
            break
        z[i]=j
        a=age+1
        a[z]=0
        if viable(a,steps) and legal(z):
            return z,1,r
    return ids,1,0
