"""The translator from brain-model registers to Qwen3 word vectors, trained on EEGMAT.

Split by person: the first 26 people (Subject00 to Subject25) train it, the last 10
(Subject26 to Subject35) are never seen in training. Rest windows are paired with
" User is resting quietly" and arithmetic windows with " User is calculating mentally".
The phrases name the two tasks. They do not claim how anyone felt.
A second translator is trained on the same windows with the labels scrambled (control).

Run this file to print how well each translator tells rest from arithmetic on the
10 unseen people:   .venv/bin/python pipeline/eegmat_bridge.py
"""
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge

TRAIN_PEOPLE, TEST_PEOPLE = list(range(0, 26)), list(range(26, 36))
REST, ARITHMETIC = ("resting", "quietly"), ("calculating", "mentally")  # used as " User is <a> <b>"
ALPHA = 10.0

REGISTERS = Path(__file__).parent / "registers_eegmat.npz"

def load(path=REGISTERS):
    d = np.load(path)
    return d["X"].reshape(len(d["X"]), -1), d["subject"], d["task"], d["start"]

def fit(calm_vecs, over_vecs, path=REGISTERS):
    """calm_vecs / over_vecs: (4, dim) word vectors of the two phrases.
    Returns per-window predictions for the unseen people from the real and the
    scrambled-label translator, each (windows, 4, dim), plus the window labels."""
    X, subject, task, start = load(path)
    train, test = np.isin(subject, TRAIN_PEOPLE), np.isin(subject, TEST_PEOPLE)
    hard = task[train] == "arithmetic"
    Y = np.where(hard[:, None], over_vecs.reshape(1, -1), calm_vecs.reshape(1, -1))
    # Rest recordings are three times longer, so weight the two kinds of window equally.
    w = np.where(hard, 0.5 / hard.sum(), 0.5 / (~hard).sum()) * len(hard)
    real = Ridge(alpha=ALPHA).fit(X[train], Y, sample_weight=w)
    perm = np.random.default_rng(42).permutation(len(Y))
    shuffled = Ridge(alpha=ALPHA).fit(X[train], Y[perm], sample_weight=w[perm])
    shape = (int(test.sum()), 4, -1)
    return dict(real=real.predict(X[test]).reshape(shape), shuffled=shuffled.predict(X[test]).reshape(shape),
                subject=subject[test], task=task[test], start=start[test])

def position(pred, calm_vecs, over_vecs):
    """Where each prediction sits on the line from the rest phrase (0) to the arithmetic
    phrase (1), using the two words that differ between the phrases."""
    a, b = calm_vecs[2:].ravel(), over_vecs[2:].ravel()
    return (pred[:, 2:].reshape(len(pred), -1) - a) @ (b - a) / ((b - a) @ (b - a))

if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    # Stand-in targets: position only depends on the 0/1 direction, not on the actual word vectors.
    calm, over = np.zeros((4, 2)), np.zeros((4, 2)); over[2:] = 1.0
    out = fit(calm, over)
    y = out["task"] == "arithmetic"
    print(f"unseen people: {len(TEST_PEOPLE)}, windows: {len(y)} ({int((~y).sum())} rest, {int(y.sum())} arithmetic)")
    for name in ("real", "shuffled"):
        p = position(out[name], calm, over)
        per = [roc_auc_score(y[out["subject"] == s], p[out["subject"] == s]) for s in TEST_PEOPLE]
        print(f"{name:9s} translator: rest-vs-arithmetic AUC {roc_auc_score(y, p):.3f} (0.5 = guessing) | "
              f"per person median {np.median(per):.2f}, above chance {sum(a > 0.5 for a in per)}/10 | "
              f"mean position rest {p[~y].mean():.2f}, arithmetic {p[y].mean():.2f} | "
              f"windows on the arithmetic side: rest {np.mean(p[~y] > 0.5):.0%}, arithmetic {np.mean(p[y] > 0.5):.0%}")
    X, subject, task, _ = load(); tr, te = np.isin(subject, TRAIN_PEOPLE), np.isin(subject, TEST_PEOPLE)
    hard = task[tr] == "arithmetic"; w = np.where(hard, 0.5 / hard.sum(), 0.5 / (~hard).sum()) * len(hard)
    rng = np.random.default_rng(0); null = []
    for _ in range(200):
        perm = rng.permutation(len(hard))
        null.append(roc_auc_score(y, Ridge(alpha=ALPHA).fit(X[tr], hard[perm].astype(float), sample_weight=w[perm]).predict(X[te])))
    real_auc = roc_auc_score(y, Ridge(alpha=ALPHA).fit(X[tr], hard.astype(float), sample_weight=w).predict(X[te]))
    print(f"200 scrambled-label translators: AUC mean {np.mean(null):.3f}, highest {np.max(null):.3f}; real {real_auc:.3f}, p = {(1 + sum(n >= real_auc for n in null)) / 201:.3f}")
