"""The shared evaluation harness: one function runs any method on any dataset
under the protocol in Section 6 of the proposal.

For each seed:
  1. split into train/test (stratified 80/20, or time-ordered),
  2. get validation scores for every training row (5-fold CV out-of-fold
     scores, or a single holdout), refitting the preprocessor in each fold,
  3. choose tau on those validation scores only: the FPR = a point and the
     cost-minimizing point for each review fee,
  4. refit preprocessor + method on the whole training set, score the test set
     once, and compute every metric with the thresholds from step 3.

Test labels are only touched in step 4, after every choice has been made.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .data import Preprocessor
from .splits import cv_folds, holdout_fold, random_split, time_holdout_fold, time_split

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _fit_and_score(make_scorer, seed, ds, fit_rows, score_rows, time_feature):
    pre = Preprocessor(time_feature).fit(ds.X.iloc[fit_rows])
    scorer = make_scorer(seed)
    t0 = time.perf_counter()
    scorer.fit(pre.transform(ds.X.iloc[fit_rows]), ds.y[fit_rows])
    fit_time = time.perf_counter() - t0
    X_score = pre.transform(ds.X.iloc[score_rows])
    t0 = time.perf_counter()
    s = np.asarray(scorer.score(X_score), dtype=float)
    score_time = time.perf_counter() - t0
    return s, fit_time, score_time


def evaluate(method, make_scorer, ds, split="random", seeds=range(5), val="cv",
             n_folds=5, a=1e-3, c_revs=(2, 5, 10), time_feature="raw",
             save_scores=True, verbose=True):
    """Run one method and return a DataFrame with one row per seed.

    method       name used in the results table, e.g. "logreg+weights"
    make_scorer  function seed -> fresh scorer (see scorers.py); called once
                 per fold and once for the final fit, so nothing leaks between fits
    split        "random" (stratified 80/20) or "time" (first 1.5 days / last 0.5)
    val          "cv" (n_folds-fold CV, the default) or "holdout" (one 20%
                 validation set, for slow methods). The time split always uses
                 the last 20% of the training period.
    """
    rows = []
    for seed in seeds:
        if split == "random":
            tr, te = random_split(ds, seed)
            folds = (cv_folds(ds.y[tr], n_folds, seed) if val == "cv"
                     else holdout_fold(ds.y[tr], seed))
        elif split == "time":
            tr, te = time_split(ds)
            folds = time_holdout_fold(ds.time[tr])
        else:
            raise ValueError(split)

        # Validation scores. In CV each training row is scored once, by the model
        # that didn't see it, and the scores are pooled to choose tau.
        s_val = np.full(len(tr), np.nan)
        fold_auprc, fold_auc = [], []
        for fit_pos, val_pos in folds:
            s, _, _ = _fit_and_score(make_scorer, seed, ds, tr[fit_pos], tr[val_pos],
                                     time_feature)
            s_val[val_pos] = s
            fold_auprc.append(M.auprc(ds.y[tr[val_pos]], s))
            fold_auc.append(M.roc_auc(ds.y[tr[val_pos]], s))
        has_val = ~np.isnan(s_val)
        y_val, s_val = ds.y[tr][has_val], s_val[has_val]

        tau_a = M.threshold_at_fpr(y_val, s_val, a)
        tau_cost = {}
        if ds.amount is not None:
            amt_val = ds.amount[tr][has_val]
            tau_cost = {c: M.cost_optimal_threshold(y_val, s_val, amt_val, c)
                        for c in c_revs}

        # Final fit on the whole training set; the test set is scored once.
        s_te, fit_time, score_time = _fit_and_score(make_scorer, seed, ds, tr, te,
                                                    time_feature)
        y_te = ds.y[te]

        row = dict(method=method, dataset=ds.name, split=split, seed=seed,
                   n_train=len(tr), n_test=len(te), n_fraud_test=int(y_te.sum()),
                   cv_auprc=np.mean(fold_auprc), cv_roc_auc=np.mean(fold_auc),
                   test_auprc=M.auprc(y_te, s_te), test_roc_auc=M.roc_auc(y_te, s_te),
                   tau_fpr=tau_a)
        at_a = M.rates_at(y_te, s_te, tau_a)
        row.update({f"{k}_at_fpr": v for k, v in at_a.items()})
        if ds.amount is not None:
            amt_te = ds.amount[te]
            row["cost_flag_none"] = float(amt_te[y_te == 1].sum())  # reference: no model
            for c, tau in tau_cost.items():
                at_c = M.rates_at(y_te, s_te, tau)
                row[f"cost_c{c}"] = M.dollar_cost(y_te, s_te, tau, amt_te, c)
                row[f"recall_c{c}"] = at_c["recall"]
                row[f"f1_c{c}"] = at_c["f1"]
                row[f"n_flagged_c{c}"] = at_c["n_flagged"]
        row.update(fit_time_s=fit_time, score_time_s=score_time,
                   score_us_per_row=1e6 * score_time / len(te))
        rows.append(row)

        if save_scores:
            out = RESULTS_DIR / "scores" / f"{ds.name}_{split}_{method}_seed{seed}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, y=y_te, s=s_te, test_idx=te)
        if verbose:
            print(f"  {method:<24} {split:<6} seed {seed}: "
                  f"AUPRC {row['test_auprc']:.3f} (cv {row['cv_auprc']:.3f})  "
                  f"ROC {row['test_roc_auc']:.3f}  recall@FPR={a:g} "
                  f"{row['recall_at_fpr']:.3f}  fit {fit_time:.1f}s")
    return pd.DataFrame(rows)


def save_results(df, filename):
    """Append rows to results/<filename>.csv (creates it the first time)."""
    path = RESULTS_DIR / f"{filename}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a", header=not path.exists(), index=False)
    return path


DEFAULT_SUMMARY = ["test_auprc", "test_roc_auc", "recall_at_fpr", "f1_at_fpr",
                   "cost_c5", "fit_time_s"]


def summarize(df, columns=DEFAULT_SUMMARY, digits=3):
    """One line per (dataset, split, method): 'mean +/- 95% CI half-width'."""
    columns = [c for c in columns if c in df]
    out = []
    for key, g in df.groupby(["dataset", "split", "method"], sort=False):
        line = dict(zip(["dataset", "split", "method"], key), n_seeds=len(g))
        for c in columns:
            m, h = M.ci95(g[c])
            line[c] = f"{m:.{digits}f}" if np.isnan(h) else f"{m:.{digits}f} ± {h:.{digits}f}"
        out.append(line)
    return pd.DataFrame(out)
