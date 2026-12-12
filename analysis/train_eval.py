"""Rest-vs-arithmetic AUC of the translator on the 26 people it was fitted on and on the 10 held out people,
for the real labels and for the scrambled-label control (scored against the true labels).
Run: .venv/bin/python analysis/train_eval.py > analysis/train_eval.txt"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "pipeline"))
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from eegmat_bridge import load, TRAIN_PEOPLE, TEST_PEOPLE, ALPHA

X, subject, task, _ = load(); tr, te = np.isin(subject, TRAIN_PEOPLE), np.isin(subject, TEST_PEOPLE)
hard = task[tr] == "arithmetic"; yt = task[te] == "arithmetic"
w = np.where(hard, 0.5 / hard.sum(), 0.5 / (~hard).sum()) * len(hard)
print(f"fitted on {tr.sum()} windows ({(~hard).sum()} rest, {hard.sum()} arithmetic), held out {te.sum()} ({(~yt).sum()} rest, {yt.sum()} arithmetic)")
for name, perm in (("real", np.arange(len(hard))), ("shuffled", np.random.default_rng(42).permutation(len(hard)))):
    m = Ridge(alpha=ALPHA).fit(X[tr], hard[perm].astype(float), sample_weight=w[perm])
    print(f"{name:9s} AUC on the people it was fitted on {roc_auc_score(hard, m.predict(X[tr])):.4f} | on held out people {roc_auc_score(yt, m.predict(X[te])):.4f}")
