"""Wrappers that turn every method into the same two calls:

    scorer.fit(X, y)       X already preprocessed; y is the training labels
    scorer.score(X) -> s   larger s = more suspicious

The harness only ever calls these two methods, which is what keeps the
supervised and unsupervised comparison on equal terms.
"""
import numpy as np


class SupervisedScorer:
    """Any sklearn-style classifier (LogisticRegression, SVC, KNN, LightGBM...).

    resampler: optional imbalanced-learn object (RandomUnderSampler, SMOTE, or a
    pipeline of both). It's applied inside fit(), so it only ever sees the
    training rows of the current fold.
    """

    def __init__(self, estimator, resampler=None):
        self.estimator = estimator
        self.resampler = resampler

    def fit(self, X, y):
        if self.resampler is not None:
            X, y = self.resampler.fit_resample(X, y)
        self.estimator.fit(X, y)
        return self

    def score(self, X):
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(X)[:, 1]
        return self.estimator.decision_function(X)


class DetectorScorer:
    """Any unsupervised detector (PyOD or sklearn).

    fit_on='all'   fit on every training row with labels thrown away (main setting,
                   ~0.17% contaminated with fraud).
    fit_on='legit' fit on legit training rows only (the D0 upper-bound variant).

    PyOD's decision_function already means "larger = more anomalous". sklearn's
    IsolationForest/OneClassSVM score_samples mean "larger = more normal", so
    those are negated.
    """

    def __init__(self, estimator, fit_on="all"):
        assert fit_on in ("all", "legit")
        self.estimator = estimator
        self.fit_on = fit_on

    def fit(self, X, y):
        if self.fit_on == "legit":
            X = X[y == 0]
        self.estimator.fit(X)          # labels never passed to the detector
        return self

    def score(self, X):
        est = self.estimator
        if hasattr(est, "decision_scores_"):        # PyOD
            return est.decision_function(X)
        return -est.score_samples(X)               # sklearn


class RandomScorer:
    """Sanity baseline: its test AUPRC should come out near the fraud rate."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        return self

    def score(self, X):
        return self.rng.random(len(X))
