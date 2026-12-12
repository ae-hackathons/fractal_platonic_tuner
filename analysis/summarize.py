"""Summarize the counterbalanced probe and resample whole people (not prompts).
Pass a CSV file path if using another run.
"""
import csv,sys
from collections import defaultdict
import numpy as np

def interval(values):
    z=np.asarray(values)
    draws=np.random.default_rng(42).choice(z,size=(20000,len(z))).mean(axis=1)
    return np.round([z.mean(), *np.percentile(draws,[2.5,97.5])],4)

def summarize(path):
    with open(path,newline='') as f:
        rows=list(csv.DictReader(f))
    cells=defaultdict(list)
    keys=set()
    for r in rows:
        key=tuple(r[k] for k in ('probe','key','task','person','order','prompt'))
        assert key not in keys
        keys.add(key)
        cells[key[:4]].append(float(r['log_odds']))
    prefix=rows[0]['probe']=='prefix'
    assert len(rows)==(500 if prefix else 2100)
    print('Rows',len(rows),'min / median / max probability mass for the pair',
          np.percentile([float(r.get('pair_mass') or r.get('mass_AB')) for r in rows],[0,50,100]))
    for task in (('prefix',) if prefix else ('label','style','source')):
        if not prefix:
            block=[r for r in rows if r['probe']==task]
            choices=sum((float(r['log_odds'])>0)==(r['order']=='0') for r in block)
            print(task,'letter A wins',choices,'of',len(block))
        cellkeys=[k for k in cells if k[0]==task]
        if len(cellkeys)!=50 or not all(len(cells[k])==(2 if task=='label' else 10 if prefix else 20) for k in cellkeys):
            print('incomplete:',task)
            continue
        print('\n',task)
        scores={}
        for group,kind in [('original','rest'),('original','arithmetic'),('reversed','rest'),('reversed','arithmetic'),('shuffled','arithmetic')]:
            v=np.array([cells[task,group,kind,str(p)] for p in range(26,36)])
            scores[group,kind]=v
            if prefix:
                print(group,kind,'mean log odds (brief vs detailed)',round(v.mean(),4))
                continue
            print(group,kind, 'mean log odds',round(v.mean(),4),'wins', (v>0).sum(),'of',v.size,'order breakdown', (v[:,::2]>0).sum(),(v[:,1::2]>0).sum())
        for title,fn in [('log odds',lambda x:x),('fraction choosing first concept',lambda x:(x>0).astype(float))]:
            if prefix and title!='log odds': continue
            ar,rest,rev,revrest,shuf=[fn(scores[k]).mean(1) for k in [('original','arithmetic'),('original','rest'),('reversed','arithmetic'),('reversed','rest'),('shuffled','arithmetic')]]
            print(title,'paired means and participant bootstrap intervals')
            for name,diff in [('original arithmetic - rest',ar-rest),('reversed arithmetic - rest',rev-revrest),('difference of those differences',(ar-rest)-(rev-revrest)),('original arithmetic - shuffled',ar-shuf)]:
                print(name,interval(diff),'positive',(diff>0).sum(),'negative',(diff<0).sum())
if __name__=='__main__':
    summarize(sys.argv[1] if len(sys.argv)>1 else 'probe.csv')
