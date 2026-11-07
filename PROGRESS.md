# Project progress tracker

**Supervised Classifiers vs. Unsupervised Anomaly Detection for Highly Imbalanced Credit-Card Fraud**
Spencer Aldrich · Samantha Scanlon · EC503 Fall 2026

**How to use this file:** when you finish something, add a line at the top of the Log (`date | who | what`), update your row in the task table, and commit this file along with your code. Anything that changes what goes into the report goes under Decisions.

## Deadlines
- **Tue 11/17**: progress report
- **Tue 12/8 and Thu 12/10**: presentations
- **Thu 12/10**: final report and code

## Tasks (proposal Table 1)

| Dates | Task | Owner | Status |
|---|---|---|---|
| 10/28–11/3 | Data loading, preprocessing, shared evaluation harness | Spencer | ✅ Done 10/28 |
| 10/28–11/3 | Synthetic generator and fraud-rate sweep | Sam | 🟡 Started 11/7 |
| 11/4–11/12 | Supervised models and imbalance fixes | Spencer | ⬜ Not started |
| 11/4–11/12 | Unsupervised detectors | Sam | ⬜ Not started |
| 11/13–11/17 | Preliminary results and progress report | Both | ⬜ |
| 11/18–11/30 | Time split, runtime, stretch goals | Both | ⬜ |
| 12/1–12/7 | Slides and rehearsal | Both | ⬜ |
| 12/1–12/10 | Final report and code | Both | ⬜ |

**Minimum for the progress report:** logistic regression and LightGBM (no fix, class weights, SMOTE), plus 2–3 detectors, on the real data with the random split, and the synthetic sweep.

## Decisions
- **Dataset size:** we drop 1,081 exact duplicate rows (19 of them fraud). That leaves **283,726 transactions and 473 frauds (0.167%)**. Use these numbers in the reports, not the proposal's 492 / 0.173%.
- **Time column:** scikit-learn's `fetch_openml` silently drops `Time`, so `load_creditcard()` reads the raw OpenML file instead.
- **Time split:** first 1.5 days for training (191,528 rows, 359 fraud), last 0.5 days for test (92,198 rows, 114 fraud).
- **Slow methods** (SVM, one-class SVM): use `evaluate(..., val="holdout")` instead of 5-fold CV.
- **Open:** keep `Time` as a raw feature (as in the proposal) or switch to time of day? We'll compare both in E4.

## Open questions
- Proposal comments on Gradescope: add any action items here.
- Synthetic data at π = 0.001 needs n ≥ 50,000 to get about 50 frauds.

## Log
- 2026-11-07 | Spencer | Set up this GitHub repo and tracker. Re-ran checks (19/19 pass) and the smoke test (same numbers as 10/28).
- 2026-10-28 | Spencer | Built `code/fraudlab`: data loading (raw OpenML file with `Time`, checksum check, duplicates dropped), train-only preprocessing, the evaluation harness (proposal Section 6 protocol), and PR-curve plots. Smoke test, random split, 5 seeds: logistic regression with class weights AUPRC 0.71 ± 0.06, isolation forest 0.16 ± 0.04, random 0.003. See `code/README.md` for how to run it and how to add methods.
- 2026-10-27 | Both | Proposal submitted.
