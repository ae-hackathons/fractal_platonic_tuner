"""Paired participant bootstrap for the exploratory 32s baseline analysis."""
import numpy as np
from decoder import decoder, auc

def calibration():
    s,y,p,_=decoder()
    keep=np.ones(len(y),bool)
    centered=p.copy()
    people=np.unique(s)
    for i in people:
        ix=np.where((s==i)&~y)[0][:4]
        keep[ix]=False
        centered[s==i]-=p[ix].mean()
    # Compute AUC by summing correctly ordered pairs from every participant pair.
    # Each bootstrap replicate resamples participants with both of their conditions.
    def wins(z):
        a=np.zeros((len(people),len(people)))
        for u,i in enumerate(people):
            for v,j in enumerate(people):
                d=z[(s==i)&y&keep][:,None]-z[(s==j)&~y&keep][None,:]
                a[u,v]=np.sum(d>0)+.5*np.sum(d==0)
        assert np.isclose(a.sum()/counts.sum(),auc(y[keep],z[keep]))
        return a
    counts=np.outer([sum(keep&y&(s==i)) for i in people],[sum(keep&~y&(s==j)) for j in people])
    n=len(people)
    w=np.random.default_rng(42).multinomial(n,[1/n]*n,20000)
    def draws(z):
        return ((w@wins(z))*w).sum(1)/((w@counts)*w).sum(1)
    print('AUC change on 237 non-baseline windows after centering',auc(y[keep],centered[keep])-auc(y[keep],p[keep]))
    print('95% percentile interval across people',np.percentile(draws(centered)-draws(p),[2.5,97.5]))
if __name__=='__main__':
    calibration()
