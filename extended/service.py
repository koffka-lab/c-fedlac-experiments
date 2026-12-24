"""Build the separate four-slot sensitivity records and adjusted tests."""
from extended.summary import OUT,DS,pair,archive,rows,save,summarize,CNN_SEEDS
from pathlib import Path
import pandas as pd
import argparse
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parent',type=Path,default=Path('..'))
    folder=p.parse_args().parent/'repair_jobs'
    tests=[];records=[]
    for ds in DS:
        archive(folder.glob(ds+'_*.*'),OUT/f'repair_{ds}.zip')
        records+=rows(folder,ds,CNN_SEEDS)
    a=pd.DataFrame(records)
    assert len(a)==108 and not a.duplicated(['dataset','seed','method']).any()
    metrics=['accuracy','joint','goodput','jain','energy','miss','idle']
    for ds in DS:
        for metric in metrics:
            tests+=pair(a.query('dataset==@ds'),'C-FedLAC',['ELCS','FedCSGreedy'],metric,'repair',ds,'repair')
    save(a,'repair_runs');save(pd.DataFrame(tests),'repair_tests')
    summarize(a,['dataset','method'],metrics,'repair_summary')
    print(a.groupby('method').agg({'joint':'sum','accuracy':'mean','goodput':'mean','jain':'mean','idle':'mean','energy':'mean'}))
    print(pd.DataFrame(tests).query('metric=="accuracy"')[['dataset','baseline','difference','p_holm','winner']])
