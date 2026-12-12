"""Recompute contrasts in the write-up, including the original participant bootstrap.
Run this in the directory holding the repo's eval_eeg_avg.csv and the new probe CSVs.
"""
import csv
from pathlib import Path
import numpy as np

def original():
    with open('eval_eeg_avg.csv',newline='') as f:
        replies=[v for v in csv.DictReader(f) if int(v['finished'])]
    rng=np.random.default_rng(0)
    def interval(v):
        res=rng.choice(v,(5000,len(v))).mean(axis=1)
        return np.round([v.mean(),*np.percentile(res,[2.5,97.5])],2)
    for key in ('adaptation_phrases','reading_grade'):
        for instruction in ('on','off'):
            avgs={}
            for signal in ('rest','arithmetic','shuffled','state_off'):
                sub=[r for r in replies if r['condition']==signal and r['instructions'] in (instruction,'n/a')]
                avgs[signal]=np.array([np.mean([float(r[key]) for r in sub if int(r['subject'])==p]) for p in range(26,36)])
                interval(avgs[signal])
            for control in ('rest','shuffled','state_off'):
                v=interval(avgs['arithmetic']-avgs[control])
                if control=='shuffled':
                    print(key,instruction,'difference and original participant bootstrap interval',v)
    for r in replies:
        if r['subject']=='31' and r['prompt_id']=='2' and r['condition']=='arithmetic':
            print('Illustration',r['instructions'],r['position'],r['answer'][:98])

def changes():
    with open('probe.csv',newline='') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==2100
    def change(subject,key):
        def score(t):
            v=[float(r['log_odds']) for r in rows if r['probe']=='label' and r['person']==str(subject) and r['key']==key and r['task']==t]
            assert len(v)==2
            return np.mean(v)
        return score('arithmetic')-score('rest')
    d=np.array([[change(i,k) for k in ['original','reversed']] for i in range(26,36)])
    print('Per-person label contrasts, original & reversed')
    print(np.round(d,4))
    print('Reversed direction:',(d[:,0]*d[:,1]<0).sum(), 'of',len(d))
    print('Increased under original mapping:',(d[:,0]>0).sum(), 'of',len(d))
    for test in ('style','source'):
        cells=[r for r in rows if r['probe']==test]
        assert len(cells)==1000
        print(test,'A wins:',sum(float(r['log_odds'])*(-1)**int(r['order'])>0 for r in cells))
if __name__=='__main__':
    original()
    changes()
