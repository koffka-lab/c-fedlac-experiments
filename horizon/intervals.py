"""Generate the supplementary joint pass table from the paired test file."""
from pathlib import Path
import csv
import sys
base=Path(__file__).resolve().parent
tab=[]
for r in csv.DictReader((base/'results/paired.csv').open()):
    if r['metric']!='joint': continue
    ds={'tiny':'Tiny ImageNet','c10':'CIFAR-10','c100':'CIFAR-100'}[r['dataset']]
    a,b,d,l,h,p,q=(float(r[k]) for k in ['mean','other','difference','low','high','p_holm','p_holm12'])
    tab.append(f"{ds} & {r['baseline']} & {round(a*.12)} vs {round(b*.12)} & {d:.1f} & [{l:.1f}, {h:.1f}] & {p:.4f} & {q:.4f} "+r"\\")
f=base/'joint.tex'
assert len(tab)==12
s='\n'.join(tab)+'\n'
if '--write' in sys.argv:f.write_text(s)
else:assert f.read_text()==s
