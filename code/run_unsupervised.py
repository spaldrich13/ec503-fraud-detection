"""Unsupervised detectors (ECOD, COPOD, isolation forest, kNN, one-class SVM)
on synthetic and real data.

    python3 run_unsupervised.py          # uses MODE below
    python3 run_unsupervised.py synt     # or give the mode on the command line

MODE: "test"        one quick synthetic run
      "synt"        full synthetic sweep, ECOD/COPOD/IForest (~20 min)
      "real"        real credit-card data, ECOD/COPOD/IForest (~2 min)
      "demo"        kNN, kNN+legit and OCSVM on 30-d synthetic data, positive vs
                    random-sign shift (the MATLAB demo_remaining_tasks.m)
      "synt_signs"  the "synt" sweep again with the random-sign shift
      "real_more"   real data: kNN, OCSVM, and every detector refit on legit rows only
      "time"        real data, time-ordered split (first 1.5 days train, last 0.5
                    days test), all detectors including the legit-only variants
Every detector goes through evaluate(), the same protocol as the supervised
methods. Results are saved to results/unsupervised_<mode>.csv.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import OneClassSVM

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


class KNNDetector:
    """kNN distance detector: score = distance to the k-th nearest training row.

    Same as PyOD's KNN with its defaults (k = 5). Training rows are never
    scored, so there is no need to skip a row's own match.
    """

    def __init__(self, k=5):
        self.k = k

    def fit(self, X):
        self.nn_ = NearestNeighbors(n_neighbors=self.k).fit(X)
        self.decision_scores_ = None     # DetectorScorer looks for this attribute
        return self

    def decision_function(self, X):
        distances, _ = self.nn_.kneighbors(X)
        return distances[:, -1]          # k-th nearest; larger = more suspicious


class OCSVMDetector:
    """One-class SVM on a random subsample of at most max_rows training rows.

    RBF kernel with gamma = 1/d (MATLAB's KernelScale = sqrt(d)). nu = 0.01 is
    the expected fraction of outliers (MATLAB's OutlierFraction).
    """

    def __init__(self, seed=0, max_rows=10_000, nu=0.01):
        self.seed, self.max_rows, self.nu = seed, max_rows, nu

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        if len(X) > self.max_rows:
            X = X[rng.choice(len(X), self.max_rows, replace=False)]
        self.svm_ = OneClassSVM(kernel="rbf", gamma=1 / X.shape[1], nu=self.nu).fit(X)
        self.decision_scores_ = None     # DetectorScorer looks for this attribute
        return self

    def decision_function(self, X):
        return -self.svm_.decision_function(X)   # sklearn: positive = normal, so flip


METHODS = {
    "ECOD": lambda seed: DetectorScorer(TailDetector("ECOD")),
    "COPOD": lambda seed: DetectorScorer(TailDetector("COPOD")),
    "IForest": lambda seed: DetectorScorer(IsolationForest(random_state=seed)),
}

# kNN and OCSVM are slow, so they are run with val="holdout" (see PROGRESS.md).
SLOW_METHODS = {
    "kNN": lambda seed: DetectorScorer(KNNDetector()),
    "OCSVM": lambda seed: DetectorScorer(OCSVMDetector(seed)),
}

# The D0 variant: the same detectors, but fit on legit training rows only.
# This uses labels, so it is an upper bound on what a label-free detector can do.
LEGIT_ONLY_METHODS = {
    "ECOD+legit": lambda seed: DetectorScorer(TailDetector("ECOD"), fit_on="legit"),
    "COPOD+legit": lambda seed: DetectorScorer(TailDetector("COPOD"), fit_on="legit"),
    "IForest+legit": lambda seed: DetectorScorer(IsolationForest(random_state=seed),
                                                 fit_on="legit"),
    "kNN+legit": lambda seed: DetectorScorer(KNNDetector(), fit_on="legit"),
    "OCSVM+legit": lambda seed: DetectorScorer(OCSVMDetector(seed), fit_on="legit"),
}


def run_all_methods(data, seeds, methods=METHODS, **evaluate_options):
    """Run the given detectors on one dataset; return one table with all the runs."""
    print(data.summary())
    results = [evaluate(name, make, data, seeds=seeds, **evaluate_options)
               for name, make in methods.items()]
    return pd.concat(results, ignore_index=True)


def synthetic_sweep(shift):
    return [generate_synthetic(n=50_000, fraud_rate=fraud_rate, d=d, delta=delta,
                               seed=SEED, shift=shift)
            for d in [2, 30]
            for fraud_rate in [0.10, 0.01, 0.0017, 0.001]
            for delta in [1, 2, 3, 4]]


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else MODE
    methods, options = METHODS, {}           # most modes: ECOD/COPOD/IForest, 5-fold CV

    if mode == "test":
        datasets = [generate_synthetic(n=20_000, fraud_rate=0.01, d=2, delta=3, seed=SEED)]
        seeds = [0]

    elif mode == "synt":
        datasets = synthetic_sweep("positive")
        seeds = [0, 1, 2, 3, 4]

    elif mode == "real":
        datasets = [load_creditcard()]       # downloads once; duplicates removed
        seeds = [0, 1, 2, 3, 4]

    elif mode == "demo":
        datasets = [generate_synthetic(n=20_000, fraud_rate=0.01, d=30, delta=3,
                                       seed=SEED, shift=shift)
                    for shift in ["positive", "random_sign"]]
        seeds = [0]
        methods = {**SLOW_METHODS, "kNN+legit": LEGIT_ONLY_METHODS["kNN+legit"]}
        options = dict(val="holdout")

    elif mode == "synt_signs":
        datasets = synthetic_sweep("random_sign")
        seeds = [0, 1, 2, 3, 4]

    elif mode == "real_more":
        datasets = [load_creditcard()]
        seeds = [0, 1, 2, 3, 4]
        methods = {**SLOW_METHODS, **LEGIT_ONLY_METHODS}
        options = dict(val="holdout")

    elif mode == "time":
        datasets = [load_creditcard()]
        seeds = [0]                          # the split is fixed, so one run per method
        methods = {**METHODS, **SLOW_METHODS, **LEGIT_ONLY_METHODS}
        options = dict(split="time")         # the time split picks its own validation set

    else:
        sys.exit(f"Unknown mode '{mode}'. Use test, synt, real, demo, synt_signs, "
                 f"real_more or time.")

    (RESULTS_DIR / f"unsupervised_{mode}.csv").unlink(missing_ok=True)   # start fresh
    for data in datasets:
        results = run_all_methods(data, seeds, methods, **options)
        save_results(results, f"unsupervised_{mode}")
        print(summarize(results).to_string(index=False))
        print()
