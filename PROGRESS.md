# Progress

Supervised Classifiers vs. Unsupervised Anomaly Detection for Highly Imbalanced Credit-Card Fraud
Spencer Aldrich, Samantha Scanlon

When you finish something, add a line to the top of the log (`date | who | what`) and update your row in the task table.

## Deadlines

- Tue 11/17: progress report
- Tue 12/8, Thu 12/10: presentations
- Thu 12/10: final report and code

## Tasks

| Dates | Task | Owner | Status |
|---|---|---|---|
| 10/28-11/3 | Data loading, preprocessing, evaluation code | Spencer | Done 10/28 |
| 10/28-11/3 | Synthetic generator and fraud-rate sweep | Sam | Done 11/13 (both sweeps run) |
| 11/4-11/12 | Supervised models and imbalance fixes | Spencer | Done 12/5 (logreg, LightGBM, linear SVM, kNN x none/weights/SMOTE/under/SMOTE+under) |
| 11/4-11/12 | Unsupervised detectors | Sam | Done 12/3 (ECOD, COPOD, IForest, kNN, OCSVM, legit-only) |
| 11/13-11/17 | Preliminary results, progress report | Both | Done 11/17 (10/10) |
| 11/18-11/30 | Time split, runtime, random-sign shift, CV tuning | Both | Done 12/5 |
| 12/1-12/7 | Slides and rehearsal | Both | In progress (outline 12/5) |
| 12/1-12/10 | Final report and code | Both | Not started |

Needed for the progress report:
- Spencer: logistic regression and LightGBM (no fix, class weights, SMOTE) on the real data.
- Sam: 2-3 detectors (e.g. ECOD, COPOD, isolation forest) on the real data, and the synthetic fraud-rate sweep.

## Files

| Sam | Spencer | Shared (check with the other first) |
|---|---|---|
| `code/fraudlab/synthetic.py` | `code/run_supervised.py` | other `code/fraudlab/` files |
| `code/run_unsupervised.py` | | `README.md`, `code/README.md` |

Either of us can edit `PROGRESS.md` at any time.

## Decisions

- Dataset: 283,726 transactions, 473 fraud (0.167%), after removing 1,081 duplicate rows (19 fraud). Use these numbers in the reports, not 492 / 0.173%.
- The standard sklearn loader drops the Time column, so we read the original file to keep it.
- Time split: train on the first 1.5 days (191,528 rows, 359 fraud), test on the last 0.5 days (92,198 rows, 114 fraud).
- Slow detectors (one-class SVM, kNN detector) use `val="holdout"`. The linear SVM and kNN classifier turned out fast enough for 5-fold CV like everything else.
- Time stays a raw feature. On the time split, raw Time, time of day and no Time give the same results (checked 12/5 with ECOD, logreg, LightGBM).
- Tuning: one setting per model, chosen by mean CV AUPRC over 5 seeds (`python3 run_supervised.py tune`). It changed no conclusion (largest test gain +0.007), so reported results use library defaults.

## Open questions

- Synthetic data at 0.1% fraud needs at least 50,000 rows.

## Log

- 2026-12-10 | Spencer | Presentation given (slides in `Presentation/`). Added the early/late table (`make_early_late_table.py`), the final report draft (`Final_Report/`) and the progress report (`Progress_Report/`). Rewrote `README.md` for the code submission.

- 2026-12-05 | Spencer | Added time split, undersampling, SMOTE+undersampling, linear SVM, kNN classifier, CV tuning (no conclusion changes), Figures 4–6.
- 2026-12-02 | Sam| Added kNN and one-class SVM detectors, legit-only (D0) variants and a random-sign suthetic shift (modes demo, real_more, synt_signs in run_unsupervised.py). 
- 2026-11-08 | Spencer | Added run_supervised.py (logistic regression and LightGBM, each with no fix, class weights, SMOTE). Real data, 5 seeds, AUPRC: logreg 0.73, +weights 0.71, +SMOTE 0.72; lgbm 0.75, +weights 0.82, +SMOTE 0.83. LightGBM needs min_child_weight=1 or unweighted training diverges at this fraud rate.
- 2026-11-08 | Spencer | Switched `run_unsupervised.py` to the shared `evaluate()` so the detectors use the same split, thresholds and metrics as the supervised side. Sam's ECOD/COPOD function is unchanged. Real data, 5 seeds: ECOD AUPRC 0.21 ± 0.03, COPOD 0.20 ± 0.02, IForest 0.16 ± 0.04 (`results/unsupervised_real.csv`).
- 2026-11-07 | Sam | Added `fraudlab/synthetic.py` (Gaussian generator) and `run_unsupervised.py` (ECOD, COPOD, isolation forest on synthetic and real data).
- 2026-11-07 | Spencer | Set up the repo, README files and this tracker. Re-ran checks (all pass) and the demo (same results as 10/28).
- 2026-10-28 | Spencer | Built `code/fraudlab`: data loading (with Time, duplicates removed), training-only preprocessing, the evaluation harness (proposal Section 6), PR plots. Demo, real data, 5 seeds: logistic regression with class weights AUPRC 0.71 ± 0.06, isolation forest 0.16 ± 0.04, random 0.003.
- 2026-10-27 | Both | Proposal submitted.
