"""Metrics, thresholds and confidence intervals (Section 6 of the proposal).

Convention everywhere: a larger score s(x) is more suspicious, and
y_hat = 1{s(x) > tau}.
"""
import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def auprc(y, s):
    """Area under the PR curve, computed as average precision [6].
    A random scorer gets about pi (the fraud rate) [5]."""
    return average_precision_score(y, s)


def roc_auc(y, s):
    return roc_auc_score(y, s)


def threshold_at_fpr(y_val, s_val, a=1e-3):
    """Neyman-Pearson operating point: tau is the (1 - a)-quantile of the
    validation scores of legitimate transactions, so about a fraction a of
    legit rows score above it. Only needs legit rows."""
    return float(np.quantile(s_val[y_val == 0], 1 - a))


def confusion_at(y, s, tau):
    y_hat = s > tau
    tp = int(np.sum(y_hat & (y == 1)))
    fp = int(np.sum(y_hat & (y == 0)))
    fn = int(np.sum(~y_hat & (y == 1)))
    tn = int(np.sum(~y_hat & (y == 0)))
    return tp, fp, fn, tn


def rates_at(y, s, tau):
    """Recall, FPR, precision and F1 at a fixed threshold."""
    tp, fp, fn, tn = confusion_at(y, s, tau)
    recall = tp / (tp + fn) if tp + fn else np.nan
    fpr = fp / (fp + tn) if fp + tn else np.nan
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return dict(recall=recall, fpr=fpr, precision=precision, f1=f1,
                n_flagged=tp + fp)


def dollar_cost(y, s, tau, amount, c_rev):
    """C(tau) = sum of Amount over missed frauds + c_rev * (# false alarms)."""
    y_hat = s > tau
    missed = amount[(y == 1) & ~y_hat].sum()
    false_alarms = np.sum((y == 0) & y_hat)
    return float(missed + c_rev * false_alarms)


def cost_optimal_threshold(y, s, amount, c_rev):
    """The tau that minimizes C(tau) on (validation) data.

    Only thresholds at the distinct score values matter. With the distinct
    scores u_0 < u_1 < ... and tau = u_j, rows with score <= u_j are passed
    and rows above are flagged, so both cost terms are cumulative sums.
    """
    u, inv = np.unique(s, return_inverse=True)
    fraud_amt = np.bincount(inv, weights=amount * (y == 1), minlength=len(u))
    legit_cnt = np.bincount(inv, weights=(y == 0).astype(float), minlength=len(u))
    missed = np.cumsum(fraud_amt)
    false_alarms = legit_cnt.sum() - np.cumsum(legit_cnt)
    cost = missed + c_rev * false_alarms
    flag_all_cost = c_rev * legit_cnt.sum()     # tau = -inf flags everything
    j = int(np.argmin(cost))
    return -np.inf if flag_all_cost < cost[j] else float(u[j])


def ci95(values):
    """Mean and half-width of the 95% CI: m_bar +/- t_{0.975,n-1} * s / sqrt(n)."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n < 2:
        return (v.mean() if n else np.nan), np.nan
    half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return v.mean(), half
