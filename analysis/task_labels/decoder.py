"""Fractal Platonic Tuner. Run from the project folder with Python 3.12 + NumPy.
Source revision 3a67ca89d707ecefe8a264e9d55aa4b0d6fd9afd.
"""
from pathlib import Path
import ast, csv
import numpy as np

def auc(y, s):
    comparisons=s[y][:,None]-s[~y][None,:]
    return (np.sum(comparisons>0)+.5*np.sum(comparisons==0))/comparisons.size

def decoder():
    d=np.load('registers_eegmat.npz')
    x=d['X'].reshape(len(d['X']),-1).astype(float)
    train=d['subject']<26
    y=d['task']=='arithmetic'
    a,b=x[train],x[~train]
    labels=y[train].astype(float)
    # Dual form of weighted Ridge(alpha=10, fit_intercept=True) for two fixed targets.
    def predict(z):
        w=len(z)*.5/np.where(z==1,z.sum(),len(z)-z.sum())
        avg=np.average(a,axis=0,weights=w)
        centered=a-avg
        dual=np.linalg.solve(centered@centered.T+np.diag(10/w),z-.5)
        return (b-avg)@(centered.T@dual)+.5
    p=predict(labels)
    control=predict(np.random.default_rng(42).permutation(labels))
    return d['subject'][~train],y[~train],p,control

def inputs():
    # Read the two constants without importing the app or executing project code.
    return {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(Path('eval_eeg.py').read_text()).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['PROMPTS','ADAPT']}

def audit():
    terms=inputs()['ADAPT']
    with open('eval_eeg_avg.csv', newline='') as f:
        rows=list(csv.DictReader(f))
    def count(row,vocab):
        text=row['answer'].lower().replace('’',"'")
        return sum(text.count(term) for term in vocab)
    assert len(rows)==700 and all(count(r,terms)==int(r['adaptation_phrases']) for r in rows)
    print('Verified scores:',len(rows),'finished:',sum(int(r['finished']) for r in rows))
    for instruction in ['on','off']:
        for terms2 in [terms,[w for w in terms if w not in ('overwhelm','confus')]]:
            pair=[]
            for c in ['arithmetic','shuffled']:
                cell=[r for r in rows if r['instructions']==instruction and r['condition']==c and r['finished']=='1']
                assert len(cell)==100
                pair.append(sum(count(r,terms2) for r in cell)/len(cell))
            print('instruction',instruction, 'terms',len(terms2), 'arithmetic, shuffled',pair, 'difference',round(pair[0]-pair[1],3))

if __name__=='__main__':
    s,y,p,c=decoder()
    print('Held-out windows:',len(s),'real, shuffled AUC',auc(y,p),auc(y,c))
    # Exploratory calibration. Exclude the first 4 resting windows in both arms.
    eligible=np.ones(len(s),bool)
    for i in np.unique(s):
        eligible[np.where((s==i)&~y)[0][:4]]=False
    for name,raw in [('trained',p),('shuffled',c)]:
        centered=raw.copy()
        for i in np.unique(s):
            centered[s==i]-=raw[(s==i)&~eligible].mean()
        print(name,'on the same',sum(eligible),'test windows, AUC before / after subtracting a 32s baseline:',
              auc(y[eligible],raw[eligible]),auc(y[eligible],centered[eligible]))
    print('Average scores by person, before normalization:')
    for i in np.unique(s):
        print(i,*[round(a[(s==i)&(y==t)].mean(),4) for a,t in [(p,False),(p,True),(c,True)]])
    audit()
