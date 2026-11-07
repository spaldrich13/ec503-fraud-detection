"""Loading the real credit-card data and the train-only preprocessing step.

Every dataset (real or synthetic) is passed around as a `Dataset`, so the
harness never needs to know where the data came from.
"""
import gzip
import hashlib
import io
import ssl
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# OpenML 1597 [4]. sklearn's fetch_openml drops Time because OpenML marks it as
# the row-id attribute, so we read the raw ARFF file ourselves.
ARFF_URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"
ARFF_MD5 = "178bcf9bb1f31a3dfe12d0e577884add"   # md5 of the uncompressed file
ARFF_PATH = DATA_DIR / "creditcard.arff.gz"


@dataclass
class Dataset:
    """X: features (DataFrame). y: 0 = legit, 1 = fraud.
    amount: raw dollar amounts for the cost metric, or None (synthetic data).
    time: seconds since the first transaction for the time split, or None."""
    name: str
    X: pd.DataFrame
    y: np.ndarray
    amount: np.ndarray | None = None
    time: np.ndarray | None = None

    def __len__(self):
        return len(self.y)

    @property
    def fraud_rate(self):
        return float(self.y.mean())

    def summary(self):
        return (f"{self.name}: {len(self):,} rows, {int(self.y.sum()):,} fraud "
                f"({100 * self.fraud_rate:.3f}%), {self.X.shape[1]} features")


def _download_arff():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # python.org builds on macOS ship without CA certificates; use certifi if present.
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = None
    print(f"Downloading {ARFF_URL} (~150 MB) ...")
    with urllib.request.urlopen(ARFF_URL, context=ctx) as r:
        raw = r.read()
    if hashlib.md5(raw).hexdigest() != ARFF_MD5:
        raise RuntimeError("Downloaded file does not match OpenML's md5 checksum")
    with gzip.open(ARFF_PATH, "wb") as f:
        f.write(raw)


def load_creditcard(drop_duplicates=True, verbose=True):
    """European credit-card fraud data [1,4]: 284,807 rows, 492 fraud.

    The file is sorted by Time. 1,081 rows (19 of them fraud) are exact copies
    of an earlier row, including Time and the label. We drop them by default so
    that a copy can't land in train while its twin is in test. No two rows share
    the same features with different labels.
    """
    if not ARFF_PATH.exists():
        _download_arff()
    lines = gzip.open(ARFF_PATH, "rb").read().split(b"\n")
    start = next(i for i, l in enumerate(lines) if l.strip().lower() == b"@data")
    names = [l.split()[1].decode() for l in lines[:start]
             if l.lower().startswith(b"@attribute")]
    df = pd.read_csv(io.BytesIO(b"\n".join(lines[start + 1:])),
                     names=names, quotechar="'")

    n_raw = len(df)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)

    ds = Dataset(name="creditcard",
                 X=df.drop(columns="Class"),
                 y=df["Class"].to_numpy(dtype=int),
                 amount=df["Amount"].to_numpy(dtype=float),
                 time=df["Time"].to_numpy(dtype=float))
    if verbose:
        print(ds.summary() + f"  [{n_raw - len(df):,} duplicate rows dropped]")
    return ds


class Preprocessor:
    """Fitted on training rows only, then applied unchanged to val/test rows.

    - Amount -> log(1 + Amount) to reduce skew (the raw amount stays in
      Dataset.amount for the cost metric).
    - Time: 'raw' keeps seconds-since-start (as in the proposal), 'hour' uses
      time of day (it carries over from day 1 to day 2), 'drop' removes it.
    - Every column is then standardized with the training mean and std.
    Columns that aren't named Amount or Time (e.g. synthetic data) are just
    standardized.
    """

    def __init__(self, time_feature="raw"):
        assert time_feature in ("raw", "hour", "drop")
        self.time_feature = time_feature

    def _transform_columns(self, X):
        X = X.copy()
        if "Amount" in X:
            X["Amount"] = np.log1p(X["Amount"])
        if "Time" in X:
            if self.time_feature == "hour":
                X["Time"] = (X["Time"] % 86400) / 3600
            elif self.time_feature == "drop":
                X = X.drop(columns="Time")
        return X

    def fit(self, X):
        Z = self._transform_columns(X)
        self.columns_ = list(Z.columns)
        self.mean_ = Z.mean().to_numpy()
        self.std_ = Z.std(ddof=0).replace(0, 1).to_numpy()
        return self

    def transform(self, X):
        Z = self._transform_columns(X)[self.columns_].to_numpy(dtype=float)
        return (Z - self.mean_) / self.std_
