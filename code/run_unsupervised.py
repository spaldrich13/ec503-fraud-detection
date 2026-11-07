"""Unsupervised detectors (ECOD, COPOD, isolation forest) on synthetic and real data.

    python3 run_unsupervised.py          # uses MODE below
    python3 run_unsupervised.py synt     # or give the mode on the command line

MODE: "test" (one quick synthetic run), "synt" (full synthetic sweep),
      "real" (real credit-card data).
Each detector is scored on ALL rows with no labels, then AP and ROC AUC are
computed against the true labels.
"""
import sys

import numpy as np
from scipy.stats import rankdata, skew
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score

from fraudlab import load_creditcard
from fraudlab.synthetic import generate_synthetic

MODE = "test"
SEED = 0
METHOD_NAMES = ["ECOD", "COPOD", "IForest"]


def ecod_copod_scores(X):
    """Return (ECOD score, COPOD score) for every row of X (n x d array)."""
    n, d = X.shape

    r = rankdata(X, axis=0)                  # average rank for ties, like tiedrank
    left_prob = r / n
    right_prob = (n - r + 1) / n
    zero_left = -np.log(left_prob)
    zero_right = -np.log(right_prob)

    # skew-corrected tail: use the left tail for columns with negative skew
    column_skew = skew(X, axis=0)
    zero_skew = np.where(column_skew < 0, zero_left, zero_right)

    # ECOD: sum over columns first, THEN take the max of the three sums
    s_left = zero_left.sum(axis=1)
    s_right = zero_right.sum(axis=1)
    s_skew = zero_skew.sum(axis=1)
    ecod = np.maximum(np.maximum(s_left, s_right), s_skew)

    # COPOD (as in PyOD): in each column take the larger of the skew-corrected
    # tail and the average of the two tails, THEN sum over columns
    copod = np.maximum(zero_skew, (zero_left + zero_right) / 2).sum(axis=1)
    return ecod, copod


def average_precision(y, score):
    """Same calculation as the MATLAB loop: mean of precision@k at each fraud."""
    order = np.argsort(-score, kind="stable")
    y_sorted = y[order]
    k = np.arange(1, len(y) + 1)
    tp = np.cumsum(y_sorted)
    return float(np.sum(tp / k * y_sorted) / y.sum())


def score_all_methods(X, y, seed):
    """Return [(method name, AP, AUC), ...] for ECOD, COPOD and IForest."""
    ecod, copod = ecod_copod_scores(X)
    iforest = IsolationForest(random_state=seed).fit(X)
    iforest_score = -iforest.score_samples(X)        # sklearn: larger = more normal
    scores = [ecod, copod, iforest_score]
    return [(name, average_precision(y, s), roc_auc_score(y, s))
            for name, s in zip(METHOD_NAMES, scores)]


def run_synthetic(n, fraud_rates, ds, deltas, seed):
    rows = []
    for d in ds:
        for fraud_rate in fraud_rates:
            for delta in deltas:
                data = generate_synthetic(n, fraud_rate, d, delta, seed)
                X, y = data.X.to_numpy(), data.y
                print(f"gauss{d}d_pi{fraud_rate:g}_delta{delta:g}: n={n}, frauds={y.sum()}")
                for name, ap, auc in score_all_methods(X, y, seed):
                    rows.append((d, fraud_rate, delta, name, ap, auc))

    print(" d | fraud_rate | delta | method | AP | AUC")
    for d, fr, delta, name, ap, auc in rows:
        print(f" {d:2d} | {fr:9g} | {delta:5g} | {name:<8s} | {ap:.4f} | {auc:.4f}")


def run_real(X, y, seed):
    n, d = X.shape
    print(f"real_data: n={n}, frauds={y.mean():g}")
    print(" d | fraud_rate | method | AP | AUC")
    for name, ap, auc in score_all_methods(X, y, seed):
        print(f" {d:2d} | {y.mean():9g} | {name:<8s} | {ap:.4f} | {auc:.4f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else MODE

    if mode == "test":
        run_synthetic(n=20_000, fraud_rates=[0.01], ds=[2], deltas=[3], seed=SEED)

    elif mode == "synt":
        run_synthetic(n=50_000, fraud_rates=[0.10, 0.01, 0.0017, 0.001],
                      ds=[2, 30], deltas=[1, 2, 3, 4], seed=SEED)

    elif mode == "real":
        data = load_creditcard()          # downloads once; duplicates removed
        run_real(data.X.to_numpy(dtype=float), data.y, SEED)

    else:
        sys.exit(f"Unknown mode '{mode}'. Use test, synt or real.")
