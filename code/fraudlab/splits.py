"""Train/test splits and the validation folds used to choose the threshold.

All functions return integer row indices into the Dataset.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


def random_split(ds, seed, test_size=0.2):
    """Stratified 80/20 split. Repeated with 5 seeds in the experiments."""
    idx = np.arange(len(ds))
    return train_test_split(idx, test_size=test_size, stratify=ds.y,
                            random_state=seed)


def time_split(ds, cutoff_days=1.5):
    """First 1.5 days -> train, last 0.5 days -> test (no shuffling)."""
    if ds.time is None:
        raise ValueError(f"{ds.name} has no time column")
    is_train = ds.time < cutoff_days * 86400
    return np.flatnonzero(is_train), np.flatnonzero(~is_train)


def cv_folds(y_train, n_folds, seed):
    """Stratified K-fold inside the training set: list of (fit, val) positions."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y_train)), y_train))


def holdout_fold(y_train, seed, val_size=0.2):
    """A single stratified validation set, for methods too slow for 5-fold CV."""
    pos = np.arange(len(y_train))
    fit, val = train_test_split(pos, test_size=val_size, stratify=y_train,
                                random_state=seed)
    return [(fit, val)]


def time_holdout_fold(time_train, val_size=0.2):
    """Last 20% of the training period is the validation set (time split)."""
    order = np.argsort(time_train, kind="stable")
    n_val = int(round(val_size * len(order)))
    return [(np.sort(order[:-n_val]), np.sort(order[-n_val:]))]
