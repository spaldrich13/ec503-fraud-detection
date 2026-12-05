"""Supervised models (logistic regression, LightGBM, linear SVM, kNN) with and
without imbalance fixes.

    python3 run_supervised.py          # uses MODE below
    python3 run_supervised.py real     # or give the mode on the command line

MODE: "test"  one quick synthetic run
      "synt"  full synthetic sweep
      "real"  real credit-card data, ~10 min (kNN is most of it)
      "time"  real data, time-ordered split (first 1.5 days train, last 0.5
              days test), ~1 min
Every model goes through evaluate(), the same protocol as the unsupervised
detectors. Results are saved to results/supervised_<mode>.csv.
"""
import sys

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from fraudlab import SupervisedScorer, evaluate, load_creditcard, save_results, summarize
from fraudlab.harness import RESULTS_DIR
from fraudlab.synthetic import generate_synthetic

MODE = "test"
SEED = 0


def logreg(weighted=False):
    # class_weight="balanced" gives w_y = n / (2 n_y), the weights in proposal Section 3
    return LogisticRegression(max_iter=1000, class_weight="balanced" if weighted else None)


def lgbm(seed, weighted=False):
    # min_child_weight=1: with 0.17% fraud the default (0.001) lets near-empty leaves
    # take huge values and unweighted training diverges
    return LGBMClassifier(random_state=seed, class_weight="balanced" if weighted else None,
                          min_child_weight=1, verbose=-1)


def svm(weighted=False):
    # linear SVM; its score is the signed distance to the boundary (decision_function)
    return LinearSVC(dual=False, class_weight="balanced" if weighted else None)


def knn():
    # score = share of fraud among the 5 nearest training rows, closer rows counting
    # more. With equal votes the score could only be 0, 0.2, ..., 1, so ties are huge.
    return KNeighborsClassifier(n_neighbors=5, weights="distance")


def undersample(seed):
    # drop legit training rows at random until the two classes are the same size
    return RandomUnderSampler(random_state=seed)


def smote_undersample(seed):
    # SMOTE up to 1 fraud per 10 legit, then drop legit rows until it is 1 per 2
    return Pipeline([("smote", SMOTE(sampling_strategy=0.1, random_state=seed)),
                     ("under", RandomUnderSampler(sampling_strategy=0.5, random_state=seed))])


# Resampling runs inside SupervisedScorer.fit, so it only ever sees training data.
METHODS = {
    "logreg":         lambda seed: SupervisedScorer(logreg()),
    "logreg+weights": lambda seed: SupervisedScorer(logreg(weighted=True)),
    "logreg+smote":   lambda seed: SupervisedScorer(logreg(), resampler=SMOTE(random_state=seed)),
    "logreg+under":   lambda seed: SupervisedScorer(logreg(), resampler=undersample(seed)),
    "logreg+smote+under": lambda seed: SupervisedScorer(logreg(),
                                                        resampler=smote_undersample(seed)),
    "lgbm":           lambda seed: SupervisedScorer(lgbm(seed)),
    "lgbm+weights":   lambda seed: SupervisedScorer(lgbm(seed, weighted=True)),
    "lgbm+smote":     lambda seed: SupervisedScorer(lgbm(seed), resampler=SMOTE(random_state=seed)),
    "lgbm+under":     lambda seed: SupervisedScorer(lgbm(seed), resampler=undersample(seed)),
    "lgbm+smote+under": lambda seed: SupervisedScorer(lgbm(seed),
                                                      resampler=smote_undersample(seed)),
    "svm":            lambda seed: SupervisedScorer(svm()),
    "svm+weights":    lambda seed: SupervisedScorer(svm(weighted=True)),
    "knn":            lambda seed: SupervisedScorer(knn()),
    "knn+smote":      lambda seed: SupervisedScorer(knn(), resampler=SMOTE(random_state=seed)),
}


def run_all_methods(data, seeds, **evaluate_options):
    """Run every model on one dataset; return one table with all the runs."""
    print(data.summary())
    results = [evaluate(name, make, data, seeds=seeds, **evaluate_options)
               for name, make in METHODS.items()]
    return pd.concat(results, ignore_index=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else MODE
    options = {}                             # most modes: random split, 5-fold CV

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

    elif mode == "time":
        datasets = [load_creditcard()]
        seeds = [0]                          # the split is fixed, so one run per method
        options = dict(split="time")         # the time split picks its own validation set

    else:
        sys.exit(f"Unknown mode '{mode}'. Use test, synt, real or time.")

    (RESULTS_DIR / f"supervised_{mode}.csv").unlink(missing_ok=True)   # start fresh
    for data in datasets:
        results = run_all_methods(data, seeds, **options)
        save_results(results, f"supervised_{mode}")
        print(summarize(results).to_string(index=False))
        print()
