"""Mean-age intervention, descriptive comparison. No model or simulated points."""
from pathlib import Path
import io,sys
import numpy as np
import pandas as pd
from plots import plt,INK,SOFT,GRID,BLUE,ORANGE,STAMP
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

base=Path(__file__).parent
a=pd.read_csv(base/'results/runs.csv')
labels=['C-FedLAC','ELCS proxy','FedCS greedy']
methods=['C-FedLAC','ELCS','FedCSGreedy']
fig,axs=plt.subplots(1,3,figsize=(6.45,2.16))
fig.subplots_adjust(left=.175,right=.96,bottom=.28,top=.72,wspace=.36)
for j,(ax,metric,title) in enumerate(zip(axs,['joint','idle','energy'],['Passes out of 36','Idle rounds (%)','Energy (J/round)'])):
    for i,m in enumerate(methods):
        sub=a[a.method==m]
        y=2-i
        f=lambda z:z.sum() if j==0 else z.mean()*(100 if j==1 else 1)
        x1,x2=[f(sub[sub.rule==r][metric]) for r in ['strict','mean']]
        ax.plot([x1,x2],[y,y],lw=1.25,color=SOFT,zorder=1)
        ax.scatter([x1],[y],marker='s',s=40,facecolor='white',edgecolor=ORANGE,lw=1.4,zorder=3)
        ax.scatter([x2],[y],marker='o',s=15,color=BLUE,zorder=4)
    ax.set_yticks([2,1,0],labels if j==0 else ['', '', ''])
    ax.set_ylim(-.45,2.45)
    ax.set_title(title,pad=6)
    ax.grid(axis='x')
    ax.set_xticks([[0,12,24,36],[0,20,40,60],[0,1,2,3,4]][j])
    ax.set_xlim([(-2,38),(-4,64),(-.25,4.55)][j])
fig.legend(handles=[Line2D([],[],ls='',marker='s',markeredgewidth=1.3,markerfacecolor='white',color=ORANGE,label='Strict per-round check'),
                    Line2D([],[],ls='',marker='o',ms=4.5,color=BLUE,label='Mean allowance on fallback')],
           loc='upper center',ncol=2,bbox_to_anchor=(.546,1.015))
b=io.BytesIO()
fig.savefig(b,format='pdf',bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':STAMP,'ModDate':STAMP})
p=base/'fallback.pdf'
if '--write' in sys.argv:p.write_bytes(b.getvalue())
else:assert p.read_bytes()==b.getvalue()

