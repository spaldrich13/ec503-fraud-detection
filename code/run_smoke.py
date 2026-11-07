"""Smoke test of the full pipeline on the real data, with three throwaway
baselines: a random scorer, class-weighted logistic regression, and sklearn's
isolation forest. This exercises the supervised and unsupervised wrappers and
both splits. It isn't one of the planned experiments.

    python3 run_smoke.py        (~2 min)
"""
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression

from fraudlab import (DetectorScorer, RandomScorer, SupervisedScorer, evaluate,
                      load_creditcard, save_results, summarize)
from fraudlab.harness import RESULTS_DIR
from fraudlab.plots import plot_pr_curves

ds = load_creditcard()

methods = {
    "random": lambda seed: RandomScorer(seed),
    # class_weight="balanced" is w_y = n / (2 n_y), the weights in Section 3.
    "logreg+weights": lambda seed: SupervisedScorer(
        LogisticRegression(class_weight="balanced", max_iter=1000)),
    "iforest(sklearn)": lambda seed: DetectorScorer(
        IsolationForest(random_state=seed, n_jobs=-1)),
}

results = []
for name, make in methods.items():
    results.append(evaluate(name, make, ds, split="random"))
results.append(evaluate("logreg+weights", methods["logreg+weights"], ds,
                        split="time", seeds=[0]))

import pandas as pd
df = pd.concat(results, ignore_index=True)
path = save_results(df, "smoke_test")
print(f"\nPer-seed results saved to {path}\n")
print(summarize(df).to_string(index=False))

scores = RESULTS_DIR / "scores"
plot_pr_curves({m: scores / f"creditcard_random_{m}_seed0.npz" for m in methods},
               title="Smoke test, random split, seed 0", out="smoke_pr.png")
print(f"PR curve saved to {RESULTS_DIR / 'figures' / 'smoke_pr.png'}")
