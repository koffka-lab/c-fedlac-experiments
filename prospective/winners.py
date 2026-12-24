"""Regenerate the cross-task decisions and the 21-test prospective comparison."""
import csv
from pathlib import Path
import argparse

def read(name):
    with open(name,newline='') as f: return list(csv.DictReader(f))

def table():
    rows=read('outcomes/adjusted.csv')
    fresh=read('prospective/results/paired.csv')
    summary=read('prospective/results/summary.csv')
    tasks=['c10','c100','tiny']
    names={'c10':'CIFAR-10','c100':'CIFAR-100','tiny':'Tiny ImageNet'}
    content=['# Paired outcomes by comparator and task','',
    'The service endpoint requires the five mean limits, the minimum delivery volume and zero failed requests. The extra energy test also requires at most 3.75 J per round on average in the CNN studies. Each comparison concerns the stated implementation. ELCS and Hermes are proxies. The original and CNN implementations of several literature methods differ.','',
    '## Prospective evaluation','',
    'Each entry compares 16 matched seeds under the warm LTE forecast. A win requires a two-sided exact test with Holm correction across the 21 predeclared comparisons. The three tasks share radio seeds. The other forecast, channel and policy comparisons are descriptive.','',
    '| Reference | Comparator | Endpoint | Task | Passes | Reference only / other only | Adjusted p | Decision |',
    '|---|---|---|---|---:|---:|---:|---|']
    for r in fresh:
        content.append('| {} | {} | {} | {} | {} / {} | {} / {} | {:.5g} | {} |'.format(r['reference'],r['comparison'],r['metric'],names[r['dataset']],r['reference_pass'],r['other_pass'],r['won_pairs'],r['lost_pairs'],float(r['holm']),r['winner']))
    content+=['','## Prospective operating points','',
       'The counts are out of 48 task–seed cases. Mean joules per delivery is total energy divided by total deliveries. The wait is the maximum time since a successful update over all clients and rounds. The clock starts at zero. Overlapping conditions can account for a failure.','',
       '| Channel | Method and rule | Base | With cap | Failed uploads | J per delivery | Jain | Longest wait | CIFAR-10 % | CIFAR-100 % | Tiny % |',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['dataset']!='all':continue
        scores=[float(s['accuracy']) for s in summary if s['mode']==r['mode'] and s['arm']==r['arm'] and s['dataset']!='all']
        content.append('| {} | {} | {} | {} | {} | {:.4f} | {:.3f} | {} | {:.2f} | {:.2f} | {:.2f} |'.format(r['mode'],r['arm'],r['joint'],r['cap'],r['lost'],float(r['joules_delivery']),float(r['jain']),r['peak_wait'],*scores))
    content+=['','## Historical comparisons with a common across-task correction','',
       'Each cell contains three decisions in CIFAR-10, CIFAR-100 and Tiny ImageNet order. **R** indicates the reference won, **B** indicates the named baseline won and **?** means the test was inconclusive, including identical values. A dash means the metric was not tested. Lower energy, misses, test loss, idleness and average budget excess are preferred. All other reported outcomes favour larger values. Energy can fall when a policy stops serving clients.','',
       'Use the [adjusted contrasts](../outcomes/adjusted.csv) for point estimates, discordant counts, raw probabilities and alternative correction scopes. Historical decisions below use p_tasks for all tasks and comparators in each study family for that metric. For flexible price budgets we use p_series to span all three limits as well. The CNN primary and sensitivity families are separate. The age intervention uses one family per metric. No comparison treats shared radio seeds across tasks as independent replicates.','']
    for study in ['LTE','nominal','matched','repair','age','transfer','long','budget7.5','budget9.0','budget10.5','tight','shock','overload','exact']:
        for fam in sorted({r['family'] for r in rows if r['study']==study}):
            sub=[r for r in rows if r['study']==study and r['family']==fam]
            metrics=['joint','base_joint','accuracy','score','jain','energy','goodput','miss','idle','excess_j','testloss','passes']
            metrics=[k for k in metrics if any(r['metric']==k for r in sub)]
            content+=['### '+study+' • '+fam,'','| Reference | Comparator | '+' | '.join(metrics)+' |','|---|---|'+'---|'*len(metrics)]
            for a,b in sorted({(r['reference'],r['baseline']) for r in sub}):
                cells=[]
                for k in metrics:
                    data={r['dataset']:r for r in sub if r['metric']==k and r['reference']==a and r['baseline']==b}
                    if not data:cells.append('–');continue
                    vec=''
                    for ds in tasks:
                        r=data[ds]
                        if float(r['p_series' if fam=='pressure' else 'p_tasks'])>.05:vec+='?'
                        else:
                            sign=-1 if k in ['energy','miss','idle','excess_j','testloss'] else 1
                            vec+='R' if sign*float(r['difference'])>0 else 'B'
                    cells.append(vec)
                content.append('| '+a+' | '+b+' | '+' | '.join(cells)+' |')
            content.append('')
    return '\n'.join(content)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--write',action='store_true')
    path=Path('prospective/Comparisons.md')
    if p.parse_args().write:path.write_text(table())
    else:assert path.read_text()==table()
