"""Rebuild the exceptions table from archived results."""
from pathlib import Path
import csv,sys
root=Path(__file__).parent
rows=list(csv.DictReader((root/'results/runs.csv').open()))
tests=list(csv.DictReader((root/'results/paired.csv').open()))
out=[]
for name,label in [('C-FedLAC','C-FedLAC'),('ELCS','ELCS proxy'),('FedCSGreedy','FedCS greedy')]:
    for ds,data in [('c10','CIFAR-10'),('c100','CIFAR-100'),('tiny','Tiny ImageNet')]:
        sub=[r for r in rows if r['method']==name and r['dataset']==ds]
        passes=[sum(int(x['joint']) for x in sub if x['rule']==k) for k in ['mean','strict']]
        exceptions=sum(int(x['exceptions']) for x in sub)
        t,=[v for v in tests if v['metric']=='joint' and v['dataset']==ds and v['policy']==name]
        assert abs((passes[0]-passes[1])*100/12-float(t['difference']))<1e-8
        out.append(f"{label} & {data} & {passes[0]} vs {passes[1]} & {float(t['p_holm9']):.4f} & {exceptions} "+r"\\")
path=root/'table.tex'
s='\n'.join(out)+'\n'
if '--write' in sys.argv:path.write_text(s)
else:assert path.read_text()==s
