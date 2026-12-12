"""Follow-up wording checks on the same 140 balanced windows.
Use after controls.py. Output reproduces the data for the revised chart.
"""
from controls import read, swap, PEOPLE, auc
import numpy as np
import csv

def main():
    rows=read('window_scores.csv')+read('wording_scores.csv')
    assert len(rows)==2216+1120
    groups={}
    for r in rows:
        if int(r['start_s'])>=56: continue
        k=(r['wording'],r['map'],int(r['person']),int(r['task']),int(r['start_s']),int(r['order']))
        assert k not in groups
        groups[k]=float(r['log_odds']),float(r['raw_score'])
    counts={}
    pairs={}
    keys=[(i,t,s) for i in PEOPLE for t in [0,1] for s in range(0,56,8)]
    y=np.array([t for i,t,s in keys],dtype=bool)
    pid=np.array([i for i,t,s in keys])
    for what in ('bridge','literal','paraphrase','reordered','synonyms'):
        for mapping in ('real','shuffled'):
            form=what if what!='bridge' else 'literal'
            data=np.array([[groups[(form,mapping,*k,order)] for k in keys] for order in (0,1)])
            reference=np.array([[groups[('literal',mapping,*k,order)][1] for k in keys] for order in (0,1)])
            assert np.array_equal(data[:,:,1],reference)
            z=data[:,:,1 if what=='bridge' else 0].mean(0)
            v=np.array([auc(y[pid==i],z[pid==i]) for i in PEOPLE])
            pairs[what,mapping]=v
            pred=z>(.5 if what=='bridge' else 0)
            print(what,mapping,'mean within-person',round(v.mean(),5),'pooled',round(auc(y,z),5),'rest correct',sum(~pred&~y),'arithmetic correct',sum(pred&y),'balanced acc',round(np.mean(pred==y),5))
        gap=pairs[what,'real']-pairs[what,'shuffled']
        print('map gap, equally extreme null swaps, two-sided p',swap(gap))
        if what not in ('bridge','literal'):
            print('original minus this wording, swaps, two-sided p',swap(pairs['literal','real']-pairs[what,'real']))
    with open('wording_by_person.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['person']+['_'.join(k) for k in pairs])
        for j,i in enumerate(PEOPLE):
            w.writerow([i]+[v[j] for v in pairs.values()])
if __name__=='__main__':
    main()
