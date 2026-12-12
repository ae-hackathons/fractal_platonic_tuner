"""Sensitivity analysis for the detector only. Balanced blockwise retraining.
This changes the training set so it is not the fit used for the Qwen runs.
"""
import numpy as np
from decoder import auc
def run():
    d=np.load('registers_eegmat.npz')
    keep=d['start']<56
    pid=d['subject'][keep]
    y=d['task'][keep]=='arithmetic'
    x=d['X'][keep].reshape(len(y),-1).astype(float)
    for i in range(36):
        assert all(((pid==i)&(y==k)).sum()==7 for k in (0,1))
    a,b=x[pid<26],x[pid>=26]
    c=a-a.mean(0)
    # Equal-size pairs imply equal weights and a .5 intercept after centering.
    # Solve once for the 26 participant contributions and flip them in blocks.
    own=np.eye(26)[pid[pid<26]]*(y[pid<26,None]-.5)
    D=(b-a.mean(0))@(c.T@np.linalg.solve(c@c.T+10*np.eye(len(a)),own))
    truth=y[pid>=26]
    signs=np.random.default_rng(20261211).choice([-1,1],size=(4096,26))
    scores=D@signs.T+.5
    a0=auc(truth,D.sum(axis=1)+.5)
    null=np.array([auc(truth,s) for s in scores.T])
    n=int(np.sum(abs(null-.5)>=abs(a0-.5)-1e-10))
    print('BALANCED SENSITIVITY CHECK, bridge only. Training and test both first 7 windows per file.')
    print('train / test windows',len(a),len(b))
    print('balanced real bridge AUC',a0,'blocked null count',len(null),'mean, 2.5%, 97.5%',np.mean(null),np.percentile(null,[2.5,97.5]))
    print('absolute deviations at least as extreme',n,'two-sided Monte Carlo p with plus-one correction',(n+1)/(1+len(null)))
    print('assumption: rest & arithmetic labels exchangeable within each training participant')
    np.savetxt('training_null.csv',null,header='pooled_auc',comments='',fmt='%.9f')
if __name__=='__main__':
    run()
