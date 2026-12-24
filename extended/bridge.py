"""Score price variants under the observed-rate testbed. Uses previously run common controls."""
from extended.summary import OUT,DS,pair,archive,rows,save,summarize,CNN_SEEDS
from extended.transfer import BUDGET
import pandas as pd
from pathlib import Path
import argparse
def main(parent):
    folder=parent/'transfer_jobs'
    records=[]
    for ds in DS:
        archive(folder.glob(ds+'_*.*'),OUT/f'transfer_{ds}.zip')
        records+=rows(folder,ds,CNN_SEEDS)
        for x in rows(parent/'cnn_jobs',ds,CNN_SEEDS):
            if x['method'] in ['C-FedLAC','NoDual']: records.append(x)
    df=pd.DataFrame(records)
    assert len(df)==180 and not df.duplicated(['seed','dataset','method']).any()
    df['base_joint']=df.joint
    df['excess_j']=(df.energy-BUDGET).clip(lower=0)
    df['joint']=df.joint*(df.excess_j<=1e-10)
    save(df,'transfer_runs')
    tests=[]
    metrics=['joint','energy','accuracy','goodput','jain','excess_j','miss']
    for ds in DS:
        for metric in metrics:
            tests+=pair(df.query('dataset==@ds'),'Feedback',['C-FedLAC','NoDual','Fixed6','ScoreOnly'],metric,'transfer',ds,'transfer')
    assert len(tests)==84
    save(pd.DataFrame(tests),'transfer_tests')
    summarize(df,['dataset','method'],metrics,'transfer_summary')
    print(df.groupby('method').agg({'joint':'sum','base_joint':'sum','accuracy':'mean','energy':'mean','jain':'mean','goodput':'mean'}))
    print(pd.DataFrame(tests).query('metric in ["accuracy","energy","joint","jain"]').pivot(index='baseline',columns=['metric','dataset'],values='winner').to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parent',type=Path,default=Path('..'))
    main(p.parse_args().parent)
