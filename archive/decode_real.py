"""Can the translator read task difficulty from real EEG of people it never trained on?

Train on easiest (level 1) vs hardest (level 7) questions, leave one person out each time,
score every level of the left-out person on a 0 (easy) .. 1 (hard) line. Because the two
target phrases differ only in their last two words, the Ridge output's place on that line
equals a Ridge fit to a 0/1 label, which is what is computed here.
Run: .venv/bin/python decode_real.py
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

d = np.load("registers.npz")
X0, subj, level, correct = d["X"].reshape(len(d["X"]), -1), d["subject"], d["level"], d["correct"]
subjects = np.unique(subj)
print("answers correct per level (%):", {int(l): round(100 * correct[level == l].mean()) for l in range(1, 8)})

def per_person_z(X):
    X = X.copy()
    for s in subjects:
        m = subj == s
        X[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return X

def loso(X, alpha, rng=None):
    """Held-out position for every trial; rng shuffles the training labels (control)."""
    pos = np.zeros(len(X))
    for s in subjects:
        tr = (subj != s) & np.isin(level, [1, 7])
        y = (level[tr] == 7).astype(float)
        if rng is not None:
            y = rng.permutation(y)
        pos[subj == s] = Ridge(alpha=alpha).fit(X[tr], y).predict(X[subj == s])
    return pos

def report(name, X, alpha):
    pos = loso(X, alpha)
    ext = np.isin(level, [1, 7])
    auc = roc_auc_score(level[ext] == 7, pos[ext])
    per_subj = [roc_auc_score(level[(subj == s) & ext] == 7, pos[(subj == s) & ext]) for s in subjects]
    rng = np.random.default_rng(0)
    null = [roc_auc_score(level[ext] == 7, loso(X, alpha, rng)[ext]) for _ in range(200)]
    p = (1 + sum(n >= auc for n in null)) / 201
    means = [pos[level == l].mean() for l in range(1, 8)]
    rho = spearmanr(level, pos)
    print(f"\n{name} (alpha={alpha})")
    print(f"  easy-vs-hard on unseen people: AUC {auc:.3f} (0.5 = guessing) | shuffled-label control mean {np.mean(null):.3f}, max {np.max(null):.3f} | p={p:.3f}")
    print(f"  people above chance: {sum(a > 0.5 for a in per_subj)}/18 | per-person AUC median {np.median(per_subj):.2f}, range {min(per_subj):.2f}-{max(per_subj):.2f}")
    print("  mean position by level 1..7:", " ".join(f"{m:.3f}" for m in means))
    print(f"  position vs level, all trials: Spearman rho {rho.statistic:.3f} (p={rho.pvalue:.2g})")
    return pos

for alpha in (10.0, 1000.0):
    report("Raw registers", X0, alpha)
    pos = report("Registers centred per person", per_person_z(X0), alpha)
np.save("positions_loso.npy", pos)
