"""New figures. Use the original paper palette, sizes and deterministic metadata."""
from pathlib import Path
import numpy as np
import pandas as pd
import plots as pl
from plots import plt,INK,SOFT,GRID,BLUE,TEAL,PURPLE,ORANGE,SLATE
from matplotlib.lines import Line2D
D=Path('extended/results')
pl.OUT=D
cnn=pd.read_csv(D/'cnn_runs.csv')
price=pd.read_csv(D/'price_runs.csv')
tx=pd.read_csv(D/'transfer_runs.csv')
def policy():
    methods=['C-FedLAC','Feedback','ScoreOnly','Fixed6','Calibrated']
    colors=[SLATE,BLUE,PURPLE,ORANGE,TEAL]
    fig,axs=plt.subplots(1,2,figsize=(6.5,2.87))
    fig.subplots_adjust(top=.80,bottom=.23,left=.09,right=.975,wspace=.28)
    x=np.arange(3)
    for j,(m,c) in enumerate(zip(methods,colors)):
        agg=price[price.method==m].groupby('allowance').agg({'joint':'sum','goodput':'mean'})
        for k,col in enumerate(['joint','goodput']):
            a=axs[k]
            if k==0:
                a.bar(x+(j-2)*.168,agg[col],width=.145,color=c)
                for i,n in enumerate(agg[col]):
                    if n<36:a.text(x[i]+(j-2)*.168,n+.8,str(n),fontsize=6.7,ha='center',color=c)
            else:
                a.plot(x,agg[col],lw=1.35,color=c,marker=['o','s','D','^','v'][j],ms=4,
                       markerfacecolor=c if m=='Feedback' else 'white')
    for a,t in zip(axs,['(a) Joint passes out of 36','(b) Returns per round']):
        a.set_title(t,loc='left')
        a.set_xticks(x,['7.5','9.0','10.5'])
        a.set_xlabel('Mean energy limit (J)')
        a.grid(axis='y')
    axs[0].set(ylim=(0,40),yticks=[0,9,18,27,36])
    axs[1].set(ylim=(5.1,5.95),yticks=[5.2,5.4,5.6,5.8],xlim=(-.15,2.15))
    fig.legend(handles=[Line2D([0],[0],color=c,marker=mk,lw=1.5,ms=4,label=m)
                         for c,m,mk in zip(colors,methods,'osD^v')],loc='upper center',
               ncol=5,columnspacing=1.2,handlelength=1.6,bbox_to_anchor=(.5,1.01))
    pl.finish(fig,'pricing','Mean-energy attainment and useful service under alternative prices')
def service():
    rp=pd.read_csv(D/'repair_runs.csv')
    names=['C-FedLAC','ELCS','FedCSGreedy']
    fig,axs=plt.subplots(1,3,figsize=(6.5,2.65))
    fig.subplots_adjust(left=.18,right=.965,top=.74,bottom=.17,wspace=.29)
    y=np.arange(3)[::-1]
    for j,(metric,title) in enumerate([('goodput','Returns / round'),('jain','Jain fairness'),('accuracy','CIFAR-10 (%)')]):
        a=axs[j]
        for i,m in enumerate(names):
            q=[k[k.method==m] for k in (cnn,rp)]
            vals=[r[r.dataset=='c10'].accuracy.mean()*100 if metric=='accuracy' else r[metric].mean() for r in q]
            a.plot(vals,[y[i],y[i]],color='#B0C0CB',lw=1.6)
            for k,(v,c) in enumerate(zip(vals,[ORANGE,BLUE])):
                a.plot(v,y[i],marker=['o','D'][k],ms=[5,4][k],color=c)
                a.text(v,y[i]+(.17 if not k else -.24),format(v,'.1f' if j==2 else '.2f'),ha='center',va='center',fontsize=7,color=c)
        a.set_yticks(y,['C-FedLAC','ELCS proxy','FedCS greedy'] if j==0 else ['']*3)
        a.set_title(title,loc='center')
        a.set_ylim(-.45,2.48)
        a.set_xlim(*[(0,6.7),(0,1.12),(15,44)][j])
        a.set_xticks([[0,2,4,6],[0,.5,1],[20,30,40]][j])
        a.grid(axis='x')
    fig.legend(handles=[Line2D([0],[0],ls='',marker=mark,color=c,ms=5,label=s) for mark,c,s in
                        [('o',ORANGE,'Fallback after a failed check'),('D',BLUE,'Four slots reserved in advance')]],
               loc='upper center',ncol=2,bbox_to_anchor=(.5,1.0))
    pl.finish(fig,'repair','Effect of protecting the four longest-waiting clients')
if __name__=='__main__':policy();service()
