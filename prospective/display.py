"""Deterministic pointwise intervals, counts and evidence for each paired trial."""
from pathlib import Path
from io import BytesIO
import csv,argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path('prospective/results')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.0,'pdf.fonttype':42,'axes.linewidth':.6})
navy='#132C44'; teal='#006D68'; rust='#AE4925'; light='#DBE5E9'
def present(rows):
    figure,axes=plt.subplots(1,3,figsize=(8.65,3.85))
    figure.subplots_adjust(left=.247,bottom=.235,right=.986,top=.882,wspace=.22)
    labels=['ELCS proxy','FedCS greedy','C-FedLAC','C-FedLAC','NoDual','Static4','Fixed6']
    for i,(ax,ds,title) in enumerate(zip(axes,['c10','c100','tiny'],['CIFAR-10','CIFAR-100','Tiny ImageNet'])):
        values=[r for r in rows if r['dataset']==ds]
        assert len(values)==7
        ax.set_title(title,fontsize=10.3,color=navy,fontweight='bold',pad=8)
        ax.set_xlim(-55,105)
        ax.set_xticks([-50,0,50,100])
        ax.set_ylim(-.58,7.22)
        ax.set_yticks([])
        for sp in ax.spines.values():sp.set_visible(False)
        ax.tick_params(axis='x',length=0,colors=navy,pad=3,labelsize=8.5)
        for j in (-50,0,50,100):ax.axvline(j,color=navy if j==0 else light,lw=.75 if j==0 else .5,zorder=1)
        ax.axhline(3.8,color='#AAC2CC',linewidth=.85)
        for j,r in enumerate(values):
            y=6-j+(.66 if j<3 else 0)
            x=float(r['difference_pp'])
            shade=teal if j<3 else rust
            sig=float(r['holm'])<=.05
            lo,hi=float(r['low_pp']),float(r['high_pp'])
            ax.plot([lo,hi],[y,y],lw=1.45,color=shade,zorder=2,solid_capstyle='round')
            ax.plot(x,y,'o',ms=5.6,mfc=shade if sig else 'white',mec=shade,mew=1.2,zorder=4)
            if i==0:
                ax.text(-62,y,labels[j],ha='right',va='center',color=navy,clip_on=False,fontsize=8.7)
        if i==0:
            for y,caption,shade in [(5.66,'Ahead\nvs Strict',teal),(1.5,'Feedback\nvs listed\npolicy',rust)]:
                ax.text(-210,y,caption,va='center',ha='left',fontsize=8.7,fontweight='bold',color=shade,clip_on=False)
    figure.text(.61,.117,'Difference in joint attainment (percentage points)',ha='center',color=navy,fontsize=9.1)
    handles=[Line2D([],[],marker='o',linestyle='none',mfc=face,mec=navy,ms=5.3) for face in [navy,'white']]
    handles.append(Line2D([],[],color=navy,lw=1.5))
    figure.legend(handles,['Holm-adjusted p ≤ 0.05','Inconclusive','Pointwise 95% interval'],
                  loc='lower center',ncol=3,frameon=False,labelcolor=navy,fontsize=8.6,handletextpad=.45)
    buf=BytesIO()
    figure.savefig(buf,format='pdf',metadata={'CreationDate':None,'ModDate':None,'Creator':'Matplotlib'})
    plt.close(figure)
    return buf.getvalue()

def table(rows):
    out=[]
    ids={'c10':'C10','c100':'C100','tiny':'Tiny'}
    for i,r in enumerate(rows):
        if i and i%3==0:out.append(r'\addlinespace[2pt]')
        d=r['dataset']
        a,b=r['reference'].split('/')
        name=({'ELCS':'ELCS proxy','FedCSGreedy':'FedCS greedy'}.get(a,a) if b=='ahead' else r['comparison'].split('/')[0])
        title=('Ahead' if b=='ahead' else 'Feedback')
        out.append(f"{title} & {name} & {ids[d]} & {r['reference_pass']} & {r['other_pass']} & {r['won_pairs']} & {r['lost_pairs']} & {float(r['difference_pp']):+.2f} & {float(r['holm']):.4f} "+r'\\')
    return ('\n'.join(out)+'\n').encode()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    rows=list(csv.DictReader((root/'paired.csv').open()))
    for name,content in [('comparison.pdf',present(rows)),('paired.tex',table(rows))]:
        if args.write:(root/name).write_bytes(content)
        else:assert (root/name).read_bytes()==content
    # Apply the common correction to the historical LTE accuracy markers.
    hist=list(csv.DictReader(Path('outcomes/adjusted.csv').open()))
    contrasts=[r for r in hist if r['study']=='LTE' and r['family']=='primary' and r['metric']=='accuracy']
    assert len(contrasts)==33
    lines=Path('extended/results/cnn_table.tex').read_text().splitlines()
    aliases={'FedPPO source':'FedPPOSource','Hu histogram':'HuStream','ELCS proxy':'ELCS','Hermes proxy':'Hermes','FedCS greedy':'FedCSGreedy','Oort source':'OortSource'}
    for i in range(1,len(lines)):
        cells=lines[i].split(' & ')
        method=aliases.get(cells[0],cells[0])
        for col,ds in enumerate(['c10','c100','tiny'],start=2):
            row,=[r for r in contrasts if r['baseline']==method and r['dataset']==ds]
            cells[col]=cells[col].split('$')[0]
            if float(row['p_tasks'])<=.05:
                cells[col]+=r'$^{+}$' if float(row['difference'])>0 else r'$^{-}$'
        lines[i]=' & '.join(cells)
    tablepath=root/'cnn_adjusted.tex'
    content='\n'.join(lines)+'\n'
    if args.write:tablepath.write_text(content)
    else: assert tablepath.read_text()==content
