"""Synthetic Gaussian data for the fraud-rate sweep.

Legit rows ~ N(0, I). Fraud rows ~ N(delta * 1/sqrt(d), I), so the fraud mean
is exactly `delta` away from the legit mean no matter what d is.
"""
import numpy as np
import pandas as pd

from .data import Dataset


def generate_synthetic(n, fraud_rate, d, delta, seed):
    """Return a Dataset with n rows, d features and about n * fraud_rate frauds."""
    rng = np.random.default_rng(seed)

    n_fraud = round(n * fraud_rate)
    n_legit = n - n_fraud

    X_legit = rng.standard_normal((n_legit, d))
    shift = delta * np.ones(d) / np.sqrt(d)
    X_fraud = rng.standard_normal((n_fraud, d)) + shift

    X = np.vstack([X_legit, X_fraud])
    y = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    order = rng.permutation(n)          # shuffle so fraud rows aren't all at the end
    X, y = X[order], y[order]

    name = f"gauss{d}d_pi{fraud_rate:g}_delta{delta:g}"
    return Dataset(name=name, X=pd.DataFrame(X), y=y)
