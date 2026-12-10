"""Early vs. late test rows on the random split (supports the time-split result).

    python3 make_early_late_table.py

For each method and seed, the saved random-split test scores are divided by
Time: rows from the first 1.5 days ("early") and rows from the last 0.5 days
("late"), the same cutoff as the time split. AUPRC is computed on each part
separately, so each part keeps its own legit rows. Writes
results/early_late_table.csv (mean over 5 seeds) and prints it.
"""
import numpy as np
import pandas as pd

from fraudlab.data import load_creditcard
from fraudlab.harness import RESULTS_DIR
from fraudlab.metrics import auprc

METHODS = ["logreg", "svm", "knn", "lgbm", "lgbm+smote", "ECOD", "COPOD", "IForest"]
CUTOFF = 1.5 * 86400   # seconds, same as splits.time_split


def main():
    ds = load_creditcard(verbose=False)
    rows = []
    for method in METHODS:
        for seed in range(5):
            scores = np.load(RESULTS_DIR / "scores" / f"creditcard_random_{method}_seed{seed}.npz")
            y, s = scores["y"], scores["s"]
            early = ds.time[scores["test_idx"]] < CUTOFF
            rows.append({"method": method, "seed": seed,
                         "auprc_early": auprc(y[early], s[early]),
                         "auprc_late": auprc(y[~early], s[~early]),
                         "fraud_rate_early": y[early].mean(),
                         "fraud_rate_late": y[~early].mean()})
    table = pd.DataFrame(rows).groupby("method", sort=False).mean().drop(columns="seed")
    table.round(5).to_csv(RESULTS_DIR / "early_late_table.csv")
    print(table.round(3))


if __name__ == "__main__":
    main()
