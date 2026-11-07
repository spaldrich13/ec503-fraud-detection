# EC503 project code: fraud detection harness

Everything runs from this `code/` folder with Python 3.12.

```
pip3 install -r requirements.txt
python3 check_harness.py     # sanity checks, ~5 s
python3 run_smoke.py         # end-to-end test on the real data, ~40 s
```

The first run downloads the raw OpenML 1597 file (~69 MB compressed) into `../data/`. Results go to `../results/`:
- `*.csv` holds one row per method × split × seed;
- `scores/` holds the test scores for PR curves;
- `figures/` holds the plots.

## Layout

| File | What it does |
|---|---|
| `fraudlab/data.py` | `Dataset` container, `load_creditcard()`, `Preprocessor` (log1p Amount, standardize; fitted on training rows only) |
| `fraudlab/splits.py` | stratified 80/20 split, time-ordered split (first 1.5 days / last 0.5), CV and holdout validation folds |
| `fraudlab/scorers.py` | `SupervisedScorer`, `DetectorScorer`, `RandomScorer`: every method becomes `fit(X, y)` + `score(X)` |
| `fraudlab/metrics.py` | AUPRC (average precision), ROC AUC, the FPR = a threshold, the cost-minimizing threshold, C(τ), 95% t-interval |
| `fraudlab/harness.py` | `evaluate()` runs the whole protocol; `save_results()`, `summarize()` |
| `fraudlab/plots.py` | PR curves on shared axes from saved scores |

## Adding a method

```python
from fraudlab import *
from pyod.models.ecod import ECOD

ds = load_creditcard()
res = evaluate("ecod", lambda seed: DetectorScorer(ECOD()), ds, split="random")
save_results(res, "unsupervised")
print(summarize(res))
```

- **Supervised:** `SupervisedScorer(estimator, resampler=None)`. The resampler is any imbalanced-learn object, such as `SMOTE(random_state=seed)`. It is applied inside `fit`, so it only ever touches training folds.
- **Unsupervised:** `DetectorScorer(estimator, fit_on="all" | "legit")`. Labels are never passed to the detector. With `"legit"` it is fitted on legit rows only, which is the D0 upper-bound variant. PyOD's `decision_function` and sklearn's negated `score_samples` are both handled.
- `make_scorer` must build a **new** model every time it is called, which is once per fold plus once for the final fit. That's why every method is wrapped in a `lambda seed: ...`.
- For slow methods (SVC, one-class SVM), pass `val="holdout"`. This uses one 20% validation set instead of 5-fold CV, so there are 2 fits per seed instead of 6.

## Synthetic data (Sam)

Return a `Dataset` with plain feature columns and no amount or time:

```python
Dataset(name="gauss30_pi0.001", X=pd.DataFrame(X), y=y)
```

The harness then skips the dollar-cost columns. Only `split="random"` works because there's no time column.

## Protocol details (matches proposal Section 6)

For each seed (default 0–4), `evaluate()` does the following:
1. Splits the data 80/20 (stratified, seeded).
2. Runs 5-fold stratified CV on the 80% portion. In each fold the preprocessor and model are refitted from scratch, and the held-out fold is scored. Pooling these out-of-fold scores gives one validation score per training row.
3. Chooses τ from the validation scores only, at two operating points:
   - τ_a is the (1 − a) quantile of the legitimate validation scores (a = 10⁻³);
   - τ_c minimizes C(τ) for each c_rev ∈ {2, 5, 10}.
4. Refits on the full 80% and scores the test set once.

Columns in the results CSV:
- `test_auprc`, `test_roc_auc`, and `cv_*` (the mean over CV folds, for reporting results on the training folds);
- `recall/precision/f1/fpr_at_fpr`;
- `cost_c{2,5,10}`, `recall_c*`, `f1_c*`;
- `cost_flag_none`: the cost if nothing is flagged, as a reference;
- `fit_time_s`, `score_us_per_row`.

`summarize()` reports the mean ± t₀.₉₇₅,₄·s/√5.

The time split (`split="time"`) is a single fixed split. Its validation set is the latest 20% of the training period, and the seeds only change model randomness.

## Data notes

- sklearn's `fetch_openml(data_id=1597)` silently drops `Time`, because OpenML marks it as the row-id attribute. `load_creditcard()` reads the raw ARFF instead and checks it against OpenML's md5.
- There are 1,081 exact duplicate rows, 19 of them fraud, with identical Time, features and label. They are dropped by default (`drop_duplicates=True`), which leaves 283,726 rows and 473 fraud (0.167%). No feature vector appears with both labels.
- The time split puts 191,528 rows (359 fraud) in training and 92,198 rows (114 fraud) in test.
- `Preprocessor(time_feature=...)` controls how Time enters the model. `"raw"` (the default, as in the proposal) keeps seconds since start. `"hour"` uses time of day. `"drop"` removes it.
