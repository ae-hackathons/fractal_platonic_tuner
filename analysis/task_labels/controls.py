"""Read the new scores. Requires Python 3 and NumPy. No model or raw data needed.
Order-corrected log odds have positive sign for the arithmetic-associated option.
"""
import csv, itertools, string
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from decoder import auc
PEOPLE=range(26,36)
SIGNS=np.asarray(list(itertools.product([-1,1],repeat=10)))
def read(path):
    with open(path,newline='') as f: return list(csv.DictReader(f))
def swap(d):
    """Flip the whole recording pair together, preserving the internal time structure."""
    obs=np.mean(d)
    dist=(SIGNS@d)/10
    nex=int(np.sum(np.abs(dist)>=abs(obs)-1e-10))
    return obs,nex,nex/1024
def ranks(x):
    return ((x[:,None]>x).sum(1)+.5*(x[:,None]==x).sum(1))
def window_report():
    rows=read('window_scores.csv')
    assert len(rows)==2216
    assert len({tuple(r[k] for k in ['person','task','start_s','wording','map','order']) for r in rows})==len(rows)
    scores={}
    for form in ['literal','paraphrase']:
        for model in ['real','shuffled']:
            a=[[row for row in rows if row['wording']==form and row['map']==model and row['order']==str(j)] for j in (0,1)]
            assert len(a[0])==len(a[1])==277
            for r,q in zip(*a):
                assert all(r[k]==q[k] for k in ('person','start_s','task','raw_score'))
            x=lambda key: np.array([int(r[key]) for r in a[0]])
            subject=x('person'); y=x('task').astype(bool); start=x('start_s')
            valid=start<56
            assert np.all([sum((subject==i)&valid&(y==t))==7 for i in PEOPLE for t in [0,1]])
            l=np.asarray([[float(r['log_odds']) for r in v] for v in a])
            winA=[int(sum(l[0]>0)),int(sum(l[1]<0))]
            print(form,model,'letter A wins by order /277',winA,'min pair mass',min(float(r['mass_AB']) for v in a for r in v))
            for key,m in [('bridge',np.array([float(r['raw_score']) for r in a[0]])),(form,l.mean(axis=0))]:
                scores[key,model]=m
                print(key,model,'pooled 277',round(auc(y,m),5),'matched 140',round(auc(y[valid],m[valid]),5))
            pred=l.mean(0)>0
            tn, tp = sum(valid&~y&~pred),sum(valid&y&pred)
            print('matched 140 accuracy at zero log odds (balanced)',(tn+tp)/140,'rest correct /70',tn,'arithmetic correct /70',tp)
            print('matched 140 by order' , [round(auc(y[valid],v[valid]),4) for v in l])
    people_auc={}
    for name in ('bridge','literal','paraphrase'):
        for mapping in ('real','shuffled'):
            m=scores[name,mapping]
            v=np.array([auc(y[k],m[k]) for k in [(subject==i)&valid for i in PEOPLE]])
            people_auc[name,mapping]=v
            print(name,mapping, 'mean within-person AUC', round(v.mean(),5),'per-person',np.round(v,3))
            print('excess over .5, swaps as extreme, p',swap(v-.5))
        print(name,'real minus shuffled, swaps as extreme, p',swap(people_auc[name,'real']-people_auc[name,'shuffled']))
        print('rank correlation vs bridge (real)', np.corrcoef(*[ranks(scores[k,'real'][valid]) for k in ('bridge',name)])[0,1])
    # Pooled AUC after swapping matched 7-window blocks for individual people.
    labels=((SIGNS[:,subject[valid]-26]>0)==y[valid])
    for name in ('bridge','literal','paraphrase'):
        v={}
        for mapping in ('real','shuffled'):
            x=scores[name,mapping][valid]
            v[mapping]=np.array([auc(a,x) for a in labels])
            print(name,mapping,'pooled 140 AUC, swaps as extreme, null mean, central 95%',round(v[mapping][-1],4),sum(abs(v[mapping]-.5)>=abs(v[mapping][-1]-.5)-1e-10),v[mapping].mean(),np.percentile(v[mapping],[2.5,97.5]))
        diff=v['real']-v['shuffled']
        print(name,'pooled 140 real minus shuffled, swaps as extreme',round(diff[-1],4),sum(abs(diff)>=abs(diff[-1])-1e-10))
    with open('individual.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['person']+['_'.join(k) for k in people_auc])
        for j,i in enumerate(PEOPLE):
            w.writerow([i]+[v[j] for v in people_auc.values()])

def original_pairs():
    rows=read('probe.csv')
    for test in ['label','style','source']:
        contrasts=[]
        for key in ['original','reversed']:
            def avg(i,task):
                return np.mean([float(r['log_odds']) for r in rows if r['probe']==test and r['person']==str(i) and r['key']==key and r['task']==task])
            contrasts.append(np.array([avg(i,'arithmetic')-avg(i,'rest') for i in PEOPLE]))
        print('Original paired',test,'arithmetic minus rest and change vs reversal',swap(contrasts[0]),swap(contrasts[0]-contrasts[1]))
def clean(s):
    return s.casefold().strip(string.whitespace+string.punctuation+'“”‘’')
def quotes():
    rows=read('attribution.csv')
    assert len(rows)==990
    assert len({(r['person'],r['expected'],r['condition'],r['prompt']) for r in rows})==990
    print('ended',sum(int(r['ended']) for r in rows),'/',len(rows))
    grouped={}
    for cond in ('rest','arithmetic','shuffled','no_state','text_calm','text_overwhelmed'):
        for target in ('NONE','calm','overwhelmed'):
            b=[r for r in rows if r['expected']==target and r['condition']==cond]
            assert len(b)==(100 if cond in ('rest','arithmetic','shuffled') else 10)
            v=Counter(clean(r['reply']) for r in b)
            print(cond,target,'correct',v[target.casefold()],'of',len(b),'replies',v.most_common(6))
            grouped[cond,target]=v
    for target in ('NONE','calm','overwhelmed'):
        def values(cond):
            return np.array([np.mean([clean(r['reply'])==target.casefold() for r in rows if r['expected']==target and r['condition']==cond and r['person']==str(i)]) for i in PEOPLE])
        print('descriptive quote accuracy diff arithmetic vs shuffled',target,round(np.mean(values('arithmetic')-values('shuffled')),4))
if __name__=='__main__':
    original_pairs()
    window_report()
    quotes()
