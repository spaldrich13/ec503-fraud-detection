"""Sanity checks for the harness. Run from this folder:  python3 check_harness.py

Each check prints PASS or stops with an AssertionError.
"""
import numpy as np
import pandas as pd

from fraudlab import Dataset, Preprocessor, RandomScorer, evaluate, load_creditcard
from fraudlab import metrics as M
from fraudlab.splits import cv_folds, random_split, time_holdout_fold, time_split

rng = np.random.default_rng(0)


def check(name, cond):
    assert cond, name
    print(f"PASS  {name}")


# --- metrics on toy data -----------------------------------------------------
y = (rng.random(2000) < 0.05).astype(int)
s = rng.normal(size=2000) + 1.5 * y
amt = rng.exponential(100, size=2000)

for c in (2, 5, 10):
    tau = M.cost_optimal_threshold(y, s, amt, c)
    brute = min([M.dollar_cost(y, s, t, amt, c) for t in np.r_[-np.inf, np.unique(s)]])
    check(f"cost-optimal tau matches brute force (c_rev={c})",
          np.isclose(M.dollar_cost(y, s, tau, amt, c), brute))

s_tied = np.round(s, 1)    # many ties, like a kNN classifier's vote fractions
tau = M.cost_optimal_threshold(y, s_tied, amt, 5)
brute = min([M.dollar_cost(y, s_tied, t, amt, 5) for t in np.r_[-np.inf, np.unique(s_tied)]])
check("cost-optimal tau handles tied scores",
      np.isclose(M.dollar_cost(y, s_tied, tau, amt, 5), brute))

legit = rng.normal(size=200_000)
y_np = np.r_[np.zeros(200_000, int), np.ones(100, int)]
s_np = np.r_[legit, rng.normal(3, 1, 100)]
fpr = M.rates_at(y_np, s_np, M.threshold_at_fpr(y_np, s_np, 1e-3))["fpr"]
check(f"FPR at the Neyman-Pearson tau is ~1e-3 (got {fpr:.5f})", abs(fpr - 1e-3) < 1e-4)

m, h = M.ci95([1, 2, 3, 4, 5])
check("95% CI uses t_{0.975,4} = 2.776",
      np.isclose(h, 2.776 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5), atol=1e-3))

# --- preprocessing -----------------------------------------------------------
X = pd.DataFrame({"Time": [0.0, 3600, 90000, 172000], "Amount": [0, 9, 99, 999],
                  "V1": [1.0, 2, 3, 4]})
pre = Preprocessor().fit(X.iloc[:2])
Z = pre.transform(X)
check("preprocessor statistics come from the fitted rows only",
      np.allclose(Z[:2].mean(0), 0) and not np.allclose(Z.mean(0), 0))
check("Amount is log(1 + Amount) before scaling",
      np.isclose(pre.mean_[pre.columns_.index("Amount")], np.log1p([0, 9]).mean()))
Zh = Preprocessor("hour").fit(X).transform(X)
check("time_feature='hour' maps day-2 times back onto the 0-24 h clock",
      np.isclose(Zh[1, 0], Zh[2, 0]))     # 3600 s and 90000 s are both 1 am
check("time_feature='drop' removes Time",
      "Time" not in Preprocessor("drop").fit(X).columns_)

# --- real data and splits ----------------------------------------------------
ds = load_creditcard()
check("283,726 rows and 473 fraud after dropping duplicates",
      len(ds) == 283_726 and ds.y.sum() == 473)

tr, te = random_split(ds, seed=0)
check("random split is disjoint and covers every row",
      len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(ds))
check("random split is stratified (fraud rates within 0.01 pp)",
      abs(ds.y[tr].mean() - ds.y[te].mean()) < 1e-4)
folds = cv_folds(ds.y[tr], 5, seed=0)
check("CV validation folds partition the training set",
      np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(tr))))

tr, te = time_split(ds)
check(f"time split: every train time < every test time ({len(tr):,} / {len(te):,} rows)",
      ds.time[tr].max() < ds.time[te].min())
(fit, val), = time_holdout_fold(ds.time[tr])
check("time-split validation is the latest 20% of the training period",
      ds.time[tr][fit].max() <= ds.time[tr][val].min())

# --- end to end: a random scorer should land on the AUPRC floor (pi) ----------
res = evaluate("random", lambda seed: RandomScorer(seed), ds, seeds=[0, 1],
               save_scores=False, verbose=False)
check(f"random scorer: test AUPRC {res.test_auprc.mean():.4f} ~ pi = {ds.fraud_rate:.4f}",
      res.test_auprc.max() < 0.01)
check(f"random scorer: ROC AUC {res.test_roc_auc.mean():.3f} ~ 0.5",
      abs(res.test_roc_auc.mean() - 0.5) < 0.1)

# --- the harness also takes synthetic data (no Amount / Time) -----------------
n = 5000
y_syn = (rng.random(n) < 0.01).astype(int)
X_syn = pd.DataFrame(rng.normal(size=(n, 2)) + 3 * y_syn[:, None], columns=["x1", "x2"])
syn = Dataset("synthetic-test", X_syn, y_syn)
res = evaluate("random", lambda seed: RandomScorer(seed), syn, seeds=[0],
               save_scores=False, verbose=False)
check("harness runs on a Dataset without amount/time (cost columns skipped)",
      "cost_c5" not in res and len(res) == 1)

print("\nAll checks passed.")
