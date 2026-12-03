"""Synthetic Gaussian data for the fraud-rate sweep.

Legit rows ~ N(0, I). Fraud rows ~ N(mu, I), where mu is exactly `delta` away
from the legit mean no matter what d is. Two ways to choose the direction of mu:

  shift="positive"     mu = delta/sqrt(d) * (+1, +1, ..., +1)   (the original)
  shift="random_sign"  same size, but half the features are shifted up and half
                       down (which ones is chosen at random). Fraud is no longer
                       "larger in every feature", so it can't favour a method
                       that only looks at the right tail.
"""
import numpy as np
import pandas as pd

from .data import Dataset


def generate_synthetic(n, fraud_rate, d, delta, seed, shift="positive"):
    """Return a Dataset with n rows, d features and about n * fraud_rate frauds."""
    rng = np.random.default_rng(seed)

    n_fraud = round(n * fraud_rate)
    n_legit = n - n_fraud

    X_legit = rng.standard_normal((n_legit, d))
    if shift == "positive":
        signs = np.ones(d)
    elif shift == "random_sign":
        # as balanced as possible (d=2 gives one + and one -), in random order
        signs = rng.permutation([1.0] * ((d + 1) // 2) + [-1.0] * (d // 2))
    else:
        raise ValueError(f"shift must be 'positive' or 'random_sign', not {shift!r}")
    mu = delta * signs / np.sqrt(d)
    X_fraud = rng.standard_normal((n_fraud, d)) + mu

    X = np.vstack([X_legit, X_fraud])
    y = np.concatenate([np.zeros(n_legit, dtype=int), np.ones(n_fraud, dtype=int)])

    order = rng.permutation(n)          # shuffle so fraud rows aren't all at the end
    X, y = X[order], y[order]

    name = f"gauss{d}d_pi{fraud_rate:g}_delta{delta:g}"
    if shift != "positive":
        name += "_signs"
    return Dataset(name=name, X=pd.DataFrame(X), y=y)
