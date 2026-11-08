"""Unsupervised detectors (ECOD, COPOD, isolation forest) on synthetic and real data.

    python3 run_unsupervised.py          # uses MODE below
    python3 run_unsupervised.py synt     # or give the mode on the command line

MODE: "test" (one quick synthetic run), "synt" (full synthetic sweep, ~20 min),
      "real" (real credit-card data, ~2 min).
Every detector goes through evaluate(), the same protocol as the supervised
methods. Results are saved to results/unsupervised_<mode>.csv.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew
from sklearn.ensemble import IsolationForest

from fraudlab import DetectorScorer, evaluate, load_creditcard, save_results, summarize
from fraudlab.harness import RESULTS_DIR
from fraudlab.synthetic import generate_synthetic

MODE = "test"
SEED = 0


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


class TailDetector:
    """ECOD or COPOD from ecod_copod_scores, in the form evaluate() expects.

    fit() remembers the training rows. decision_function() scores new rows by
    ranking them together with the training rows (PyOD does the same).
    """

    def __init__(self, method):
        self.method = method                 # "ECOD" or "COPOD"

    def _scores(self, X):
        ecod, copod = ecod_copod_scores(X)
        return ecod if self.method == "ECOD" else copod

    def fit(self, X):
        self.X_train = X
        self.decision_scores_ = self._scores(X)
        return self

    def decision_function(self, X):
        both = np.vstack([self.X_train, X])
        return self._scores(both)[-len(X):]  # keep only the new rows' scores


METHODS = {
    "ECOD": lambda seed: DetectorScorer(TailDetector("ECOD")),
    "COPOD": lambda seed: DetectorScorer(TailDetector("COPOD")),
    "IForest": lambda seed: DetectorScorer(IsolationForest(random_state=seed)),
}


def run_all_methods(data, seeds):
    """Run every detector on one dataset; return one table with all the runs."""
    print(data.summary())
    results = [evaluate(name, make, data, seeds=seeds) for name, make in METHODS.items()]
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else MODE

    if mode == "test":
        datasets = [generate_synthetic(n=20_000, fraud_rate=0.01, d=2, delta=3, seed=SEED)]
        seeds = [0]

    elif mode == "synt":
        datasets = [generate_synthetic(n=50_000, fraud_rate=fraud_rate, d=d, delta=delta, seed=SEED)
                    for d in [2, 30]
                    for fraud_rate in [0.10, 0.01, 0.0017, 0.001]
                    for delta in [1, 2, 3, 4]]
        seeds = [0, 1, 2, 3, 4]

    elif mode == "real":
        datasets = [load_creditcard()]       # downloads once; duplicates removed
        seeds = [0, 1, 2, 3, 4]

    else:
        sys.exit(f"Unknown mode '{mode}'. Use test, synt or real.")

    (RESULTS_DIR / f"unsupervised_{mode}.csv").unlink(missing_ok=True)   # start fresh
    for data in datasets:
        results = run_all_methods(data, seeds)
        save_results(results, f"unsupervised_{mode}")
        print(summarize(results).to_string(index=False))
        print()
