# Code

Run all commands from this `code/` folder.

## Overview

Every method gives each transaction a score (higher = more likely fraud). `evaluate()` takes a dataset and a method and does the rest:

1. Splits the data 80% training / 20% test.
2. Trains the method on the training data.
3. Chooses the cut-off score for flagging fraud, using training data only.
4. Scores the test data and computes the metrics.
5. Repeats with 5 different random splits (seeds 0-4).

You only provide the data and the method.

## Files

| File | Purpose | Owner |
|---|---|---|
| `check_harness.py` | Tests that everything works | shared |
| `run_smoke.py` | Demo run on the real data | shared |
| `fraudlab/data.py` | Loads the real data; defines `Dataset` | shared |
| `fraudlab/harness.py` | `evaluate()`, `save_results()`, `summarize()` | shared |
| `fraudlab/scorers.py` | Wrappers that turn a model into a scorer | shared |
| `fraudlab/metrics.py` | AUPRC, cost, confidence intervals | shared |
| `fraudlab/splits.py` | Train/test splits | shared |
| `fraudlab/plots.py` | Precision-recall curves | shared |
| `fraudlab/synthetic.py` | Synthetic Gaussian data (positive or random-sign shift) | Sam |
| `run_unsupervised.py` | Detectors: ECOD and COPOD (implemented here), isolation forest, kNN detector, one-class SVM | Sam |
| `run_supervised.py` | Logistic regression, linear SVM, kNN classifier, LightGBM, and the imbalance fixes | Spencer |
| `make_figures.py` | Report and slide figures from saved results | shared |
| `make_signs_figure.py` | Shift-direction figure (synthetic data) | shared |
| `make_runtime_table.py` | Cost / runtime and time-split tables | shared |
| `make_early_late_table.py` | Early vs. late frauds within the random split | shared |

Each run script takes a mode on the command line, e.g. `python3 run_supervised.py real`. The modes are listed at the top of each script.

## How to run the demo

```
python3 run_smoke.py
```

Takes about a minute. Writes `results/smoke_test.csv` and `results/figures/smoke_pr.png`.

## How to run a detector

Create a file in `code/`, e.g. `my_first_run.py`:

```python
from sklearn.ensemble import IsolationForest
from fraudlab import load_creditcard, evaluate, summarize, DetectorScorer

data = load_creditcard()

results = evaluate(
    "isolation forest",
    lambda seed: DetectorScorer(IsolationForest(random_state=seed)),
    data,
    seeds=[0],
)

print(summarize(results).to_string(index=False))
```

Run it:

```
python3 my_first_run.py
```

Expected AUPRC is about 0.15.

- The first argument is the name used in the results table.
- `lambda seed: ...` creates a new model each time `evaluate()` needs one. Keep this pattern and change only the model inside it.
- `seeds=[0]` does one run, which is useful for testing. Remove it to do all 5 runs.

## Unsupervised detectors

ECOD and COPOD are implemented in `run_unsupervised.py` (`TailDetector`), following the papers and PyOD's approach. The kNN detector and one-class SVM are small wrappers around scikit-learn (`KNNDetector`, `OCSVMDetector`). Isolation forest is scikit-learn's.

```python
from run_unsupervised import TailDetector

results = evaluate("ECOD", lambda seed: DetectorScorer(TailDetector("ECOD")), data)
```

- `DetectorScorer` never passes the labels to the detector, and it flips scores where needed so that higher always means more suspicious.
- `DetectorScorer(TailDetector("ECOD"), fit_on="legit")` trains on legit transactions only (the legit-only variant).
- The kNN detector and one-class SVM are slow on the full data. Test with `seeds=[0]` first, and add `val="holdout"` to `evaluate(...)`. That uses 2 training rounds per seed instead of 6.

## Synthetic data

`evaluate()` accepts any `Dataset`. A `Dataset` has:

- `name`: a label for the results, e.g. `"gauss2d_pi0.01"`;
- `X`: the features, as a pandas DataFrame (one row per transaction);
- `y`: the labels, an array of 0/1 (1 = fraud).

```python
import numpy as np
import pandas as pd
from fraudlab import Dataset

# features: n x d array, labels: n zeros/ones (from your generator)

data = Dataset(name="gauss2d_pi0.01", X=pd.DataFrame(features), y=np.asarray(labels))
print(data.summary())
```

Synthetic data has no amounts or times, so the cost columns are skipped and only the random split is used.

At a 0.1% fraud rate, 50,000 rows give about 50 frauds, of which about 10 land in each test set. Use at least 50,000 rows.

## Saving results

```python
from fraudlab import save_results
save_results(results, "unsupervised")
```

This appends to `results/unsupervised.csv`, so methods can be run separately.

`summarize(results)` gives one line per method in the form `mean ± 95% CI` over the seeds.

| Column | Meaning |
|---|---|
| `test_auprc` | Main metric: area under the precision-recall curve. Random guessing gives about 0.0017. |
| `test_roc_auc` | ROC AUC. Reported for comparison with other papers; overly optimistic when fraud is rare. |
| `recall_at_fpr` | Fraction of frauds caught when 0.1% of legit transactions are flagged |
| `f1_at_fpr` | F1 score at that same cut-off |
| `cost_c5` | Missed fraud dollars + $5 per false alarm (real data only) |
| `fit_time_s` | Training time in seconds |
| `seed` | Which random split (0-4) |

## Plots

```python
from fraudlab.plots import plot_pr_curves
from fraudlab.harness import RESULTS_DIR

scores = RESULTS_DIR / "scores"
plot_pr_curves(
    {"ECOD": scores / "creditcard_random_ECOD_seed0.npz",
     "COPOD": scores / "creditcard_random_COPOD_seed0.npz"},
    title="Unsupervised detectors, real data",
    out="unsupervised_pr.png",
)
```

Test scores from every run are saved in `results/scores/` as `<dataset>_<split>_<method>_seed<k>.npz`. Plots are saved in `results/figures/`.

## Protocol details

For each seed, `evaluate()`:

1. Makes a stratified 80/20 train/test split.
2. Runs 5-fold stratified cross-validation on the 80%. The preprocessor and the model are refit in each fold, and the out-of-fold scores are pooled.
3. Chooses thresholds from those validation scores only:
   - τ_a, the (1 − a) quantile of the legit scores, with a = 10⁻³;
   - τ_c, the minimizer of C(τ) = missed fraud $ + c_rev · false alarms, for c_rev in {2, 5, 10}.
4. Refits on the full 80% and scores the test set once.

The CI is mean ± t₀.₉₇₅,₄ · s/√5. `cv_auprc` and `cv_roc_auc` are means over the folds. `cost_flag_none` is the cost of flagging nothing.

`split="time"` trains on the first 1.5 days and tests on the last 0.5 days. Validation is the last 20% of the training period, and the seeds only change model randomness.

Preprocessing (fit on training rows only): log(1 + Amount), then standardize. `time_feature="raw" | "hour" | "drop"` controls how Time is used.

Scorers:
- `SupervisedScorer(estimator, resampler=None)`: the resampler (e.g. `SMOTE(random_state=seed)`) runs inside `fit`, so it only sees training data.
- `DetectorScorer(estimator, fit_on="all" | "legit")`.

Data notes:
- sklearn's `fetch_openml(data_id=1597)` drops `Time`, so `load_creditcard()` reads the raw OpenML file and checks its md5.
- 1,081 duplicate rows (19 fraud) are removed, leaving 283,726 rows and 473 fraud.
- The time split is 191,528 train rows (359 fraud) and 92,198 test rows (114 fraud).
