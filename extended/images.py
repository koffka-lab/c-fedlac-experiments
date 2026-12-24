"""Use canonical image order and labels of prepare.py. Resize with exact box means."""
import os
import hashlib
from pathlib import Path
from io import BytesIO
from PIL import Image
import numpy as np
from prepare import acquire, cifar, tiny
ROOT=Path(__file__).resolve().parents[2]/'data'

def make(ds):
    path=acquire(ds,ROOT)
    source=tiny(path) if ds=='tiny' else cifar(path,ds)
    data=np.empty(((110000 if ds=='tiny' else 60000),16,16,3),np.uint8)
    labels=[]
    n=0
    for rgb,y in source:
        if isinstance(rgb,list):
            rgb=np.stack([np.asarray(Image.open(BytesIO(x)).convert('RGB')) for x in rgb])
        scale=rgb.shape[1]//16
        sums=rgb.reshape(len(y),16,scale,16,scale,3).sum((2,4),dtype=np.uint16)
        data[n:n+len(y)]=(sums+scale**2//2)//(scale**2)
        n+=len(y)
        labels.append(y)
    with np.load(ROOT/(ds+'.npz')) as old:
        np.testing.assert_array_equal(np.concatenate(labels),np.r_[old['y'],old['z']])
    assert n==len(data)
    out=ROOT/(ds+'_rgb.npy')
    np.save(out,data)
    print(ds,n,hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    for ds in ['c10','c100','tiny']: make(ds)
