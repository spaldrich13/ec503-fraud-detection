"""Supervised models (logistic regression, LightGBM, linear SVM, kNN) with and
without imbalance fixes.

    python3 run_supervised.py          # uses MODE below
    python3 run_supervised.py real     # or give the mode on the command line

MODE: "test"  one quick synthetic run
      "synt"  full synthetic sweep
      "real"  real credit-card data, ~10 min (kNN is most of it)
      "time"  real data, time-ordered split (first 1.5 days train, last 0.5
              days test), ~1 min
      "tune"  real data, small grid of settings per model, chosen by CV AUPRC,
              ~15 min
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


# Each model's main setting is an argument; its default is the library default,
# so every mode except "tune" uses the defaults.

def logreg(weighted=False, C=1.0):
    # class_weight="balanced" gives w_y = n / (2 n_y), the weights in proposal Section 3.
    # C = 1/lambda: smaller C means a stronger L2 penalty
    return LogisticRegression(C=C, max_iter=1000,
                              class_weight="balanced" if weighted else None)


def lgbm(seed, weighted=False, leaves=31, rate=0.1):
    # min_child_weight=1: with 0.17% fraud the default (0.001) lets near-empty leaves
    # take huge values and unweighted training diverges
    return LGBMClassifier(random_state=seed, class_weight="balanced" if weighted else None,
                          num_leaves=leaves, learning_rate=rate,
                          min_child_weight=1, verbose=-1)


def svm(weighted=False, C=1.0):
    # linear SVM; its score is the signed distance to the boundary (decision_function)
    return LinearSVC(C=C, dual=False, class_weight="balanced" if weighted else None)


def knn(k=5):
    # score = share of fraud among the k nearest training rows, closer rows counting
    # more. With equal votes the score could only be 0, 1/k, ..., 1, so ties are huge.
    return KNeighborsClassifier(n_neighbors=k, weights="distance")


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


# "tune" mode: a small grid of settings for one configuration of each model (its
# best or simplest one). The rows with the default setting (C=1, k=5, leaves=31
# rate=0.1) should match the "real" results exactly.
TUNING = {
    "logreg C=0.01": lambda seed: SupervisedScorer(logreg(C=0.01)),
    "logreg C=0.1":  lambda seed: SupervisedScorer(logreg(C=0.1)),
    "logreg C=1":    lambda seed: SupervisedScorer(logreg(C=1)),
    "logreg C=10":   lambda seed: SupervisedScorer(logreg(C=10)),

    "svm C=0.01": lambda seed: SupervisedScorer(svm(C=0.01)),
    "svm C=0.1":  lambda seed: SupervisedScorer(svm(C=0.1)),
    "svm C=1":    lambda seed: SupervisedScorer(svm(C=1)),
    "svm C=10":   lambda seed: SupervisedScorer(svm(C=10)),

    "knn k=5":  lambda seed: SupervisedScorer(knn(k=5)),
    "knn k=15": lambda seed: SupervisedScorer(knn(k=15)),
    "knn k=25": lambda seed: SupervisedScorer(knn(k=25)),
    "knn k=50": lambda seed: SupervisedScorer(knn(k=50)),

    "lgbm+smote leaves=15 rate=0.05": lambda seed: SupervisedScorer(
        lgbm(seed, leaves=15, rate=0.05), resampler=SMOTE(random_state=seed)),
    "lgbm+smote leaves=15 rate=0.1": lambda seed: SupervisedScorer(
        lgbm(seed, leaves=15, rate=0.1), resampler=SMOTE(random_state=seed)),
    "lgbm+smote leaves=31 rate=0.05": lambda seed: SupervisedScorer(
        lgbm(seed, leaves=31, rate=0.05), resampler=SMOTE(random_state=seed)),
    "lgbm+smote leaves=31 rate=0.1": lambda seed: SupervisedScorer(
        lgbm(seed, leaves=31, rate=0.1), resampler=SMOTE(random_state=seed)),
    "lgbm+smote leaves=63 rate=0.05": lambda seed: SupervisedScorer(
        lgbm(seed, leaves=63, rate=0.05), resampler=SMOTE(random_state=seed)),
    "lgbm+smote leaves=63 rate=0.1": lambda seed: SupervisedScorer(
        lgbm(seed, leaves=63, rate=0.1), resampler=SMOTE(random_state=seed)),
}


def run_all_methods(data, seeds, methods=METHODS, **evaluate_options):
    """Run the given models on one dataset; return one table with all the runs."""
    print(data.summary())
    results = [evaluate(name, make, data, seeds=seeds, **evaluate_options)
               for name, make in methods.items()]
    return pd.concat(results, ignore_index=True)


def best_settings(results):
    """For each model, the setting with the highest mean CV AUPRC (training folds
    only), then that setting's test AUPRC. Test AUPRC plays no part in the choice."""
    results = results.copy()
    results["model"] = results["method"].str.split(" ").str[0]      # "logreg C=0.1" -> "logreg"
    means = (results.groupby(["model", "method"], sort=False)[["cv_auprc", "test_auprc"]]
             .mean().round(3).reset_index())
    best_rows = means.groupby("model", sort=False)["cv_auprc"].idxmax()
    return means, means.loc[best_rows]


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else MODE
    methods, options = METHODS, {}           # most modes: every model, random split, 5-fold CV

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

    elif mode == "tune":
        datasets = [load_creditcard()]
        seeds = [0, 1, 2, 3, 4]
        methods = TUNING

    else:
        sys.exit(f"Unknown mode '{mode}'. Use test, synt, real, time or tune.")

    (RESULTS_DIR / f"supervised_{mode}.csv").unlink(missing_ok=True)   # start fresh
    for data in datasets:
        results = run_all_methods(data, seeds, methods, **options)
        save_results(results, f"supervised_{mode}")
        print(summarize(results).to_string(index=False))
        print()

    if mode == "tune":
        every_setting, chosen = best_settings(results)
        print("Mean over 5 seeds, every setting:")
        print(every_setting.to_string(index=False))
        print("\nChosen by CV AUPRC:")
        print(chosen.to_string(index=False))
