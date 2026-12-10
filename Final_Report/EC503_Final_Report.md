---
title: "Supervised Classifiers vs. Unsupervised Anomaly Detection for Highly Imbalanced Credit-Card Fraud"
subtitle: "EC 503 Learning from Data -- Final Report"
author: "Spencer Aldrich (aldrichs@bu.edu) · Samantha Scanlon (scanlons@bu.edu)"
date: "December 10, 2026"
fontsize: 12pt
geometry: margin=1in
---

# 1 Introduction

<!-- Spencer -->

Card issuers must flag fraudulent transactions in real time. A missed fraud loses the stolen amount, and a false alarm costs a review and can block a legitimate card [3]. Fraud is extremely rare: the European credit-card dataset [1,4] has 473 frauds in 283,726 transactions (0.167%), so flagging nothing is 99.83% accurate. Labels also arrive late, often after a customer disputes a charge [2], so supervised classifiers learn from few, stale examples; unsupervised anomaly detectors need no labels, at an unknown cost in performance. We measure **(G1)** the gap between the two families under identical splits and metrics, **(G2)** how imbalance fixes change each supervised model, **(G3)** how the gap changes as fraud becomes rarer (synthetic data), and **(G4)** each method's dollar cost and run time, for 14 supervised and 10 unsupervised configurations on a random and a time-ordered split.

# 2 Prior Related Work

<!-- Sam -->

Several methods identify anomalies without requiring labeled examples. Liu et al. introduced Isolation Forest, which separates outliers through random data splits [8]. One-class SVMs identify points outside a learned boundary [9], while k-nearest neighbors use distance to identify outliers [10]. Li et al. introduced ECOD, which identifies extreme feature values using empirical distributions, and COPOD, which accounts for relationships between features [11, 12]. We compare these methods to see how well they detect fraudulent transactions. For supervised learning, we evaluate LightGBM, a gradient-boosted decision tree method [13], and SMOTE, which generates synthetic minority-class examples to address class imbalance [7].

Previous research has also examined challenges specific to credit-card fraud detection. Dal Pozzolo et al. showed that undersampling can bias predicted probabilities and discussed delayed fraud labels and changing fraud patterns [1, 2, 3]. Saito and Rehmsmeier explain why precision-recall curves are useful for highly imbalanced datasets [5], while Davis and Goadrich discuss how precision-recall and ROC curves provide different perspectives on classifier performance [6]. Since fraud makes up only about 0.17% of our dataset, accuracy alone is not a meaningful measure of performance.

# 3 Problem Formulation

<!-- Spencer -->

Each transaction is $x_i \in \mathbb{R}^{30}$ ($V_1,\dots,V_{28}$, Time, Amount) with label $y_i \in \{0\ (\text{legit}), 1\ (\text{fraud})\}$ and fraud rate $\pi = P(y=1)$: 0.00167 on the real data, 0.10 to 0.001 on the synthetic data. Every method outputs a score $s(x)$ and predicts $\hat{y}(x) = \mathbb{1}\{s(x) > \tau\}$; the families differ only in how $s$ is learned. The supervised methods minimize a class-weighted, regularized empirical risk [15]
$$\hat{\theta} = \arg\min_{\theta} \frac{1}{n}\sum_{i=1}^n w_{y_i}\,\ell\big(y_i, s_\theta(x_i)\big) + \lambda\,\Omega(\theta), \qquad w_1 = \frac{n}{2n_1},\ \ w_0 = \frac{n}{2n_0}, \tag{1}$$
with the logistic loss (logistic regression) or the squared hinge loss (linear SVM); $w_1/w_0 \approx 599$, and $w_0 = w_1 = 1$ is the unweighted model. A detector is fitted to the features alone, which contain about 0.17% unlabeled fraud. Fitting it on legit rows only ($D_0$) needs labels; it tests whether removing fraud from the training data helps. A detector's $\tau_\alpha$ is also set from legit validation scores, but AUPRC does not depend on the threshold.

Threshold $\tau_\alpha$ is the $(1-\alpha)$-quantile of legit validation scores, a fixed false-positive rate $\alpha = 10^{-3}$ [15]; $\tau_c$ minimizes the dollar cost [2]
$$C(\tau) = \sum_{i:\,y_i=1,\ \hat{y}_i=0} \text{Amount}_i + c_{\text{rev}}\cdot\#\{i : y_i = 0,\ \hat{y}_i = 1\}, \qquad c_{\text{rev}} \in \{\$2, \$5, \$10\}.$$
We assume training and test rows share one distribution under the random split; the time split relaxes this.

# 4 Methods

## 4.1 Supervised methods

<!-- Spencer -->

We use three course methods and one from outside the course, at library defaults except where noted: **logistic regression** ($s(x) = \sigma(w^\top x + b)$, L2 penalty, $C = 1$, `max_iter` = 1000); the **linear SVM** (squared hinge loss, L2 penalty, $C = 1$; the score is the signed distance to the boundary); the **kNN classifier** (distance-weighted share of fraud among the $k = 5$ nearest training rows, since equal votes give huge ties); and **LightGBM** [13] (gradient-boosted trees: 100 trees, 31 leaves, learning rate 0.1, `min_child_weight` = 1, Section 7.6). The imbalance fixes are **class weights** ($w_y$ in Eq. 1), **SMOTE** [7] (synthetic frauds interpolated between neighboring frauds, to 1:1), **random undersampling** of legit rows to 1:1, and **SMOTE + undersampling** (SMOTE to 1:10, then undersampling to 1:2). Resampling runs inside `fit()`, so it sees only the current training fold. Logistic regression and LightGBM get every fix, the SVM class weights and kNN SMOTE (it has no class weights): 14 configurations.

## 4.2 Unsupervised detectors

<!-- Sam. Copied from the Word draft. Still missing: the kNN detector, the one-class SVM (10,000-row subsample, nu = 0.01) and the legit-only variant -->

For ECOD, we calculate the empirical cumulative distribution function for each feature and use it to determine the left-tail and right-tail probabilities. The final score is calculated by summing each of these scores across all features and then taking the maximum of the three sums. COPOD uses the same tail probabilities as ECOD, but combines them differently. For each feature, we take the maximum between the skew-corrected score and the average of the left-tail and right-tail scores. These values are then summed across all features to get the final anomaly score. For Isolation Forest, we use the scikit-learn implementation with its default settings, which includes 100 trees. The method works by randomly splitting the data and measuring how many splits are needed to isolate each observation. Points that are isolated with fewer splits are considered more likely to be anomalies. We use the default hyperparameters for all three methods. When scoring new observations with ECOD and COPOD, we calculate the empirical ranks using both the training data and the new observations together, following the same general approach as PyOD [14]. Isolation Forest uses its fitted trees to score the test data.

# 5 Datasets, Pre-processing and Tools

## 5.1 Synthetic data

<!-- Sam -->

For the synthetic data, we generate legitimate transactions from a multivariate normal distribution with zero mean and identity covariance. Fraudulent transactions are generated from the same distribution, but with a shifted mean: $X_{\text{legit}} \sim N(0, I_d)$ and $X_{\text{fraud}} \sim N\big(\tfrac{\delta}{\sqrt{d}}\mathbf{1}_d, I_d\big)$. This allows us to control how separated the two classes are using $\delta$, while keeping the distance between their means the same for both dimensions.

We test two dimensions, $d \in \{2, 30\}$, four mean separations, $\delta \in \{1, 2, 3, 4\}$, and four fraud rates, $\pi \in \{0.1, 0.01, 0.0017, 0.001\}$. Each dataset contains 50,000 observations, and we use five random seeds for each setting. This gives 32 different synthetic datasets. Each dataset is split into training and test sets using the same 80/20 split as the real data.

One limitation of the synthetic data is that it does not include Time or Amount, so we cannot calculate the monetary cost of missed fraud. The original generator also uses the same positive mean shift in every feature, which may favor models that are better at identifying observations in the right tail; Section 7.4 tests this with a random-sign shift.

## 5.2 Real data

<!-- Spencer -->

OpenML dataset 1597 [1,4] holds two days of European card transactions (September 2013): 28 PCA features, Time (seconds since the first transaction) and Amount. scikit-learn's loader drops Time, so we read the raw ARFF file. We remove 1,081 exact duplicates (19 fraud) that could land in both training and test, leaving 283,726 rows and 473 frauds (Appendix C). Amount becomes $\log(1+\text{Amount})$ (the raw amount is kept for the cost), and every column is standardized on the training fold; raw Time, time of day and no Time gave the same results. All code is Python 3.12 (scikit-learn, LightGBM, imbalanced-learn). One function, `evaluate()`, runs every method through `fit(X, y)` and `score(X)` and never passes labels to a detector.

# 6 Computer Experiments

<!-- Spencer -->

For each seed (0-4), `evaluate()` (1) splits the data stratified 80/20 (95 test frauds); (2) runs stratified 5-fold CV on the training part, refitting pre-processing and method on four folds, to get out-of-fold scores and the CV AUPRC; (3) chooses $\tau_\alpha$ and $\tau_c$ from those scores only; and (4) refits on all training rows and scores the test set once. Test labels are used only in step 4. The slow kNN detector and one-class SVM use a 20% validation set instead of CV. The **time split** trains on the first 1.5 days (359 frauds) and tests on the last 0.5 days (114 frauds), validating on the last 20% of the training period; it is fixed, so it is run once. Tuning by CV AUPRC changed no conclusion (largest test gain +0.008, the kNN classifier with $k = 25$), so we report defaults. The primary metric is AUPRC (average precision), since ROC AUC is optimistic when positives are this rare [5,6]; we also report ROC AUC, recall at $\tau_\alpha$, cost at $\tau_c$ and run times, as the mean over 5 seeds $\pm$ a 95% CI, $\bar{m} \pm t_{0.975,4}\, s/\sqrt{5}$ [15].

# 7 Results and Discussion

Table 1: Main configurations on the real data; all 24, with CV AUPRC, run times and every CI, are in Table D1. Random split: means over 5 seeds ($\pm$ 95% CI for test AUPRC); recall at $\tau_\alpha$; cost at $\tau_c$ with $c_{\text{rev}} = \$5$ (flagging nothing: \$11.2k). Time split: test AUPRC, one run.

| Method | Test AUPRC | ROC AUC | Recall | Cost (\$k) | Time split |
|:--------------------|:------:|:---:|:---:|:---:|:---:|
| Logistic regression | .73 $\pm$ .04 | .970 | .82 | 3.6 | .69 |
| Linear SVM | .74 $\pm$ .05 | .960 | .82 | 3.4 | .80 |
| kNN classifier | .79 $\pm$ .03 | .907 | .81 | 3.5 | .75 |
| LightGBM | .75 $\pm$ .06 | .945 | .78 | 4.7 | .59 |
| LightGBM + SMOTE | **.83 $\pm$ .05** | .968 | .84 | 3.5 | .79 |
| ECOD | .21 $\pm$ .03 | .930 | .31 | 6.4 | .06 |
| COPOD | .20 $\pm$ .02 | .942 | .30 | 6.2 | .07 |
| Isolation forest | .16 $\pm$ .04 | .946 | .23 | 7.5 | .03 |
| kNN detector | .06 $\pm$ .01 | .943 | .04 | 8.9 | .05 |
| One-class SVM | .08 $\pm$ .03 | .937 | .09 | 8.9 | .04 |
| ECOD, legit-only | .25 $\pm$ .03 | .931 | .35 | 6.6 | .08 |

## 7.1 Supervised models vs. detectors (G1)

<!-- Spencer: supervised side and ROC vs. AUPRC -->

All 14 supervised configurations reach a test AUPRC of 0.60-0.83. The best is LightGBM + SMOTE ($0.83 \pm 0.05$), and the kNN classifier with no fix ($0.79 \pm 0.03$) beats every linear configuration and plain LightGBM. At $\tau_\alpha$ the best models flag about 130-160 of 56,746 test rows and catch 75-80 of the 95 frauds. CV and test AUPRCs agree, so there is no sign of overfitting.

<!-- Sam: new paragraph, not yet in the Word draft. Numbers checked against results/unsupervised_real*.csv -->

The five detectors reach a test AUPRC of only 0.06-0.21; the best is ECOD ($0.21 \pm 0.03$), and at $\tau_\alpha$ it catches 29 of the 95 frauds, against 80 for LightGBM + SMOTE. Fitting the detectors on legit rows only ($D_0$) helps most of them, the kNN detector most (0.06 to 0.18) and the one-class SVM next (0.08 to 0.22), but isolation forest gets worse (0.16 to 0.11), and the best $D_0$ detector, ECOD, reaches only 0.25. Fraud in the training data therefore does not explain the gap.

**ROC AUC vs. AUPRC.** All 24 configurations have a ROC AUC of 0.91-0.98 but an AUPRC of 0.06-0.83, and ROC can rank them backwards: the kNN classifier has the lowest ROC AUC (0.907) but an AUPRC of 0.79, while isolation forest has 0.946 and 0.16. The false-positive rate divides by about 56,650 legit rows, so a few hundred false alarms barely move it; precision divides by the rows flagged [5,6].

## 7.2 Imbalance fixes (G2)

<!-- Spencer -->

![Test AUPRC on the real data (mean $\pm$ 95% CI, 5 seeds). Left: each supervised model with each imbalance fix on the random split; the dotted line marks no fix. Right: random split vs. time split (one run).](fig4_5_side_by_side.png){width=100%}

Whether a fix helps depends on the model (Figure 1, left). Class weights and SMOTE raise LightGBM from 0.75 to 0.82-0.83, on all five seeds (CV: 0.77 to 0.84), but no fix helps the linear models (logistic regression 0.73 to 0.71-0.72, SVM 0.74 to 0.70). Reweighting likely shifts a linear boundary without turning it, which moves the threshold but not the ranking that AUPRC measures; in a tree it changes which splits are chosen. Undersampling to 1:1 keeps only 378 of 226,602 legit rows and lowers logistic regression to 0.60 and LightGBM to 0.72 (SMOTE first limits the loss: 0.72, 0.80). SMOTE lowers the kNN classifier from 0.79 to 0.61 on every seed, likely because legit rows near the synthetic frauds gain fraud neighbors.

## 7.3 Time-ordered split

<!-- Spencer -->

A deployed model scores future transactions. On the time split (Figure 1, right) the Table 1 supervised models mostly stay at 0.69-0.80 (LightGBM + SMOTE 0.83 to 0.79), with plain LightGBM (0.75 to 0.59) the exception. The detectors collapse to 0.03-0.09 (ECOD 0.21 to 0.06), even when trained on legit rows only. The later frauds seem less extreme: within the random-split test sets, ECOD's AUPRC is 0.31 on the first 1.5 days but 0.05 on the last half day, against 0.86 and 0.75 for LightGBM + SMOTE. The later fraud rate is lower (0.124% vs. 0.187%), which lowers every AUPRC, but not six-fold. With one fixed split there are no CIs.

## 7.4 Synthetic data (G3)

<!-- Sam -->

![Test AUPRC vs. fraud rate on the synthetic data ($\delta = 3$, mean $\pm$ 95% CI, 5 seeds), for 2 and 30 features.](fig2_auprc_vs_fraud_rate.png){width=50%}

Figure 2 shows how test AUPRC changes with fraud rate for 2 and 30 features, with a mean separation of $\delta = 3$. Every method performs worse as the fraud rate decreases from 10% to 0.1%, although the size of the decrease depends on the method and feature dimension. Logistic regression performs best overall, which is expected because the two classes have identical covariance matrices and different means, making the optimal decision boundary linear. LightGBM + SMOTE performs similarly in the 2-dimensional case but falls behind logistic regression in the 30-dimensional case, particularly at lower fraud rates.

The synthetic data also revealed a bias in our original data generation. Since every feature was shifted in the positive direction for fraudulent transactions, ECOD could identify fraud by looking for unusually large feature values. This gave it an advantage in the 30-dimensional case, where its AUPRC reached about 0.43 at a 1% fraud rate. To test this, we randomized the signs of the mean shifts across features (Figure A3). ECOD's AUPRC then dropped from 0.43 to about 0.10 under the same conditions. This suggests that its original performance was partly due to the direction of the mean shift rather than a general ability to detect fraud.

## 7.5 Cost and runtime (G4)

<!-- Sam. Ranges corrected from the Word draft ($2.4k -> $3.4k, $6.0k -> $6.2k). The time-split paragraph is new. -->

The cost is the total amount of missed fraud plus a review fee for every legitimate transaction that is flagged (Section 3). Flagging nothing costs about \$11.2k. At $c_{\text{rev}} = \$5$ the supervised models reduce this to \$3.4k-\$4.7k, while the five detectors cost \$6.2k-\$8.9k (\$5.5k-\$8.1k when fitted on legit rows only). This is consistent with the AUPRC results, since the supervised models catch more fraud with fewer false alarms. The cost intervals are wide because fraud amounts vary widely (Appendix C), so missing a few large frauds changes the total a lot.

On the time split, flagging nothing costs \$16.4k. The Table 1 supervised models cost \$4.3k-\$6.3k (all 14: \$3.7k-\$7.8k) and the detectors \$8.8k-\$17.0k. Isolation forest fitted on legit rows only (\$17.0k) costs more than flagging nothing, and the kNN detector (\$16.4k) about the same.

All models train in under 1.5 seconds, so training time is not a limitation for any method. The main difference is in scoring time: both kNN methods are the slowest (about 72-156 $\mu$s per row, Table D1), because they compute distances to neighboring training rows for every new transaction.

## 7.6 Challenges

<!-- Spencer: LightGBM; Sam: ECOD vs. PyOD, shift direction -->

**LightGBM divergence.** With the default `min_child_weight` (0.001), unweighted LightGBM's test AUPRC averaged 0.12 and its training AP was also low, so training itself failed. A leaf's value is roughly its gradient sum over its hessian sum; with 0.17% fraud a small leaf has a tiny hessian sum, so the default allows extreme leaf values. Raising it to 1, chosen for stability without looking at test results, fixed this (0.75).

# 8 Conclusion

On the European card data, supervised classifiers clearly beat label-free detectors. The best supervised model, LightGBM + SMOTE, reaches a test AUPRC of 0.83 and catches 80 of 95 test frauds at a 0.1% false-alarm rate. The best detector, ECOD, reaches 0.21 and catches 29. Training the detectors on legitimate rows only raises them to at most 0.25, so fraud in the training data does not explain the gap. The gap grows on future transactions: on the time split the supervised models mostly stay at 0.69-0.80, while every detector falls to 0.03-0.09. Imbalance fixes help a flexible model (LightGBM, 0.75 to 0.83) but not the linear ones, and undersampling alone hurts. ROC AUC hides most of this difference (0.91-0.98 for all 24 configurations), so AUPRC should be the main metric for rare events. In dollars, supervised models cut the \$11.2k cost of flagging nothing to \$3.4k-\$4.7k, against \$6.2k-\$8.9k for the detectors. On synthetic data every method gets worse as fraud becomes rarer, and ECOD's 30-feature advantage came from the all-positive mean shift, so the way synthetic fraud is generated needs to be checked.

**Limitations.** One public dataset covering two days, anonymized PCA features, and a single time split with no confidence interval.

**Future work.** Use detector scores as extra features for LightGBM, test on longer data with several time splits, and measure how many labels a supervised model needs to stay ahead.

# Description of Individual Effort

<!-- Both: adapted from the Word draft with the section and appendix numbers moved to the final layout. Check who wrote what, especially Section 8 and the new paragraphs in 7.1 and 7.5. -->

**Spencer:** Wrote the data loading code, the shared evaluation harness and the supervised experiment script. Ran the real-data runs and both synthetic sweeps. For the report, wrote Sections 1, 3, 4.1, 5.2 and 6, the supervised results in 7.1 with Table 1 and Figure 1, the data and LightGBM parts of 7.3, and Appendices C and D.

**Sam:** Wrote the synthetic data generation code, the ECOD and COPOD implementations and the unsupervised experiment script. For the report, wrote Sections 2, 4.2 and 5.1, the unsupervised results in 7.1, 7.4 and 7.5, and Section 8.

# AI Use Acknowledgment

We used Claude as an assistant during this phase. It helped us to debug and review parts of the code, and translate MATLAB code into Python when needed. It also set up the Word template for this report. The design of the study, the written analysis, and final verification of all numbers and references are our own.

# References

[1] A. Dal Pozzolo, O. Caelen, R. A. Johnson, and G. Bontempi, "Calibrating probability with undersampling for unbalanced classification," in *Proc. IEEE Symposium Series on Computational Intelligence (SSCI)*, 2015, pp. 159-166.

[2] A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, and G. Bontempi, "Credit card fraud detection and concept-drift adaptation with delayed supervised information," in *Proc. International Joint Conference on Neural Networks (IJCNN)*, 2015, pp. 1-8.

[3] A. Dal Pozzolo, O. Caelen, Y.-A. Le Borgne, S. Waterschoot, and G. Bontempi, "Learned lessons in credit card fraud detection from a practitioner perspective," *Expert Systems with Applications*, vol. 41, no. 10, pp. 4915-4928, 2014.

[4] A. Dal Pozzolo, O. Caelen, and G. Bontempi, "Credit Card Fraud Detection (OpenML data set 1597)," https://www.openml.org/d/1597, accessed Oct. 2026.

[5] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, p. e0118432, 2015.

[6] J. Davis and M. Goadrich, "The relationship between precision-recall and ROC curves," in *Proc. 23rd International Conference on Machine Learning (ICML)*, 2006, pp. 233-240.

[7] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321-357, 2002.

[8] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest," in *Proc. 8th IEEE International Conference on Data Mining (ICDM)*, 2008, pp. 413-422.

[9] B. Schölkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola, and R. C. Williamson, "Estimating the support of a high-dimensional distribution," *Neural Computation*, vol. 13, no. 7, pp. 1443-1471, 2001.

[10] S. Ramaswamy, R. Rastogi, and K. Shim, "Efficient algorithms for mining outliers from large data sets," in *Proc. ACM SIGMOD International Conference on Management of Data*, 2000, pp. 427-438.

[11] Z. Li, Y. Zhao, X. Hu, N. Botta, C. Ionescu, and G. H. Chen, "ECOD: Unsupervised outlier detection using empirical cumulative distribution functions," *IEEE Transactions on Knowledge and Data Engineering*, 2022.

[12] Z. Li, Y. Zhao, N. Botta, C. Ionescu, and X. Hu, "COPOD: Copula-based outlier detection," in *Proc. IEEE International Conference on Data Mining (ICDM)*, 2020, pp. 1118-1123.

[13] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017, pp. 3146-3154.

[14] Y. Zhao, Z. Nasrullah, and Z. Li, "PyOD: A Python toolbox for scalable outlier detection," *Journal of Machine Learning Research*, vol. 20, no. 96, pp. 1-7, 2019.

[15] P. Ishwar, "EC503 Learning from Data: Lecture slides," Boston University, 2026.

# Appendix A: Extra Figures

![Figure A1: Precision-recall curves on the real data for one random split (seed 0), for two supervised models and three detectors. The supervised curves stay near precision 1 up to about 80% recall. The detectors never exceed about 0.5 precision. AP values are for this split only; Table 1 gives the means over 5 seeds.](fig1_pr_real.png){width=60%}

![Figure A2: Test AUPRC of each detector fitted on all training rows (no labels, blue) and on legitimate rows only ($D_0$, orange). The dashed line is the best supervised model (LightGBM + SMOTE, 0.83). Fitting on legitimate rows helps the kNN detector and one-class SVM most and makes isolation forest worse, but no detector exceeds 0.25.](fig6_detectors_vs_supervised.png){width=60%}

![Figure A3: Detector AUPRC vs. fraud rate on the synthetic data ($\delta = 3$, mean $\pm$ 95% CI, 5 seeds), with every feature shifted up (solid) or with a random-sign shift (dashed). With 30 features, ECOD's advantage disappears under the random-sign shift, so it came from the all-positive shift rather than from detecting fraud in general.](fig3_shift_direction.png){width=60%}

# Appendix B: Pseudo-code for Methods Outside the Course

Each algorithm is written in our notation and based on the cited paper; Sections 4.1-4.2 describe how each is used. Every method outputs a score $s(x)$, where a larger value means more suspicious. The kNN classifier and linear SVM are course methods, so they are not included.

**B.1 LightGBM [13].** Input: training rows $\{(x_i, y_i)\}_{i=1}^n$; number of rounds $M$; learning rate $\eta$; fraud weight $w_+$; GOSS fractions $a, b$ (optional).

1. Bin each feature into at most 255 histogram bins.
2. Set $F_0(x) = \log(w_+ n_1 / n_0)$ (weighted log-odds of fraud).
3. For $m = 1, \dots, M$:
    a. For each row, compute the gradient $g_i$ and second derivative $h_i$ of the logistic loss at $F_{m-1}(x_i)$; multiply both by $w_+$ if $y_i = 1$.
    b. (Optional, GOSS) Keep the $a n$ rows with the largest $|g_i|$, randomly sample $b n$ of the remaining rows, and multiply the sampled rows' $g_i, h_i$ by $(1-a)/b$.
    c. Grow a regression tree $f_m$ leaf-wise: repeatedly split the leaf whose best histogram split gives the largest gain, until the leaf limit is reached.
    d. Update $F_m(x) = F_{m-1}(x) + \eta f_m(x)$.
4. Output $s(x) = 1/(1 + e^{-F_M(x)})$.

Figure B1: LightGBM training loop, based on Ke et al. [13] (Secs. 2-3, Algs. 1-2). We use the LightGBM library with logistic loss and $w_+$ set by `scale_pos_weight`; GOSS is optional.

**B.2 SMOTE [7].** Input: fraud rows $P$ in the training fold; number of neighbors $k = 5$; number of synthetic rows $N$.

1. Repeat $N$ times: (a) pick a fraud row $x$ from $P$ at random; (b) find its $k$ nearest neighbors within $P$ and pick one of them, $\tilde{x}$, at random; (c) draw $u$ uniformly from $[0, 1]$ and add the new row $x + u(\tilde{x} - x)$ with label 1.
2. Output the training fold with the $N$ new rows added.

Figure B2: SMOTE, based on Chawla et al. [7], Sec. 4.2. Applied to training folds only.

**B.3 Isolation forest [8].** Input: training rows $X$; number of trees $t = 100$; subsample size $\psi = 256$.

1. Set the depth limit $L = \lceil \log_2 \psi \rceil$.
2. For $b = 1, \dots, t$: draw $\psi$ rows from $X$ without replacement and build tree $T_b$ = Grow(sample, 0).
3. Grow$(S, e)$: if $e \ge L$ or $S$ has at most one row, return a leaf that stores $|S|$. Otherwise pick a feature $q$ at random and a split value $p$ uniformly between the minimum and maximum of feature $q$ in $S$; return a node with children Grow$(\{x \in S : x_q < p\}, e+1)$ and Grow$(\{x \in S : x_q \ge p\}, e+1)$.
4. Path length $h_b(x)$: the number of edges from the root of $T_b$ to the leaf that $x$ reaches, plus $c$(size of that leaf).
5. Here $c(n) = 2H(n-1) - 2(n-1)/n$ for $n > 1$ and $c(1) = 0$, where $H(i) \approx \ln i + 0.5772$.
6. Output $s(x) = 2^{-\bar{h}(x)/c(\psi)}$, where $\bar{h}(x)$ is the average of $h_b(x)$ over the $t$ trees.

Figure B3: Isolation forest, based on Liu et al. [8], Sec. 4 and Eqs. (1)-(2). Scores near 1 mean the row is isolated quickly.

**B.4 One-class SVM [9].** Input: random subsample of $m \approx 10^4$ training rows; $\nu \in (0, 1]$; RBF kernel $k(x, x') = \exp(-\gamma\|x - x'\|^2)$.

1. Solve the dual problem: minimize $\frac{1}{2}\sum_i\sum_j \alpha_i\alpha_j k(x_i, x_j)$ subject to $0 \le \alpha_i \le 1/(\nu m)$ and $\sum_i \alpha_i = 1$.
2. Pick any $i$ with $0 < \alpha_i < 1/(\nu m)$ and set $\rho = \sum_j \alpha_j k(x_j, x_i)$.
3. Output $s(x) = \rho - \sum_i \alpha_i k(x_i, x)$. Rows outside the learned boundary get $s(x) > 0$.

Figure B4: One-class SVM, based on Schölkopf et al. [9], Sec. 4. Our score is the negative of their decision function, so larger means more suspicious.

**B.5 kNN distance detector [10].** Input: standardized training rows $X$; $k = 5$.

1. Build a KD-tree or ball tree on $X$.
2. For a query row $x$, find its $k$ nearest rows in $X$, excluding $x$ itself if it is in $X$.
3. Output $s(x)$ = distance from $x$ to its $k$-th nearest neighbor.

Figure B5: kNN distance detector, based on the outlier score of Ramaswamy et al. [10], Sec. 3.1.

**B.6 ECOD [11].** Input: training rows $X$ ($n \times d$); query rows $Q$ to score.

1. Stack $Z = [X; Q]$, with $N = n + |Q|$ rows. Training and query rows are ranked together, as in PyOD [14].
2. For each feature $j = 1, \dots, d$: (a) $r_{ij}$ = rank of $Z_{ij}$ within column $j$ (ties get their average rank); (b) left-tail value $F^L_{ij} = r_{ij}/N$, right-tail value $F^R_{ij} = (N - r_{ij} + 1)/N$; (c) $\gamma_j$ = sample skewness of column $j$.
3. For each row $i$, sum over features: $O_L(i) = -\sum_j \log F^L_{ij}$, $O_R(i) = -\sum_j \log F^R_{ij}$, $O_{\text{auto}}(i) = -\sum_j \log(F^L_{ij}$ if $\gamma_j < 0$, else $F^R_{ij})$.
4. Output $s(i) = \max\{O_L(i), O_R(i), O_{\text{auto}}(i)\}$ for each query row.

Figure B6: ECOD, based on Li et al. [11], Sec. 3. As in the paper, we sum over features first and then take the largest of the three sums; PyOD [14] instead takes the maximum within each feature and then sums (Section 7.6).

**B.7 COPOD [12].** Input: same as B.6.

1. Compute $F^L_{ij}$, $F^R_{ij}$ and $\gamma_j$ exactly as in B.6, steps 1-2.
2. For each row $i$ and feature $j$: $t_{ij} = \max\{-\log(F^L_{ij}$ if $\gamma_j < 0$, else $F^R_{ij}),\ \frac{1}{2}(-\log F^L_{ij} - \log F^R_{ij})\}$.
3. Output $s(i) = \sum_j t_{ij}$.

Figure B7: COPOD, as implemented in PyOD [14], based on Li et al. [12], Sec. III. The paper instead takes the largest of the three feature-summed tail scores; we follow PyOD's per-feature version, which makes COPOD's scores differ from ECOD's.

# Appendix C: Dataset Statistics

Table C1: Rows and frauds in each split.

| | Rows | Fraud | Fraud rate |
|:--|--:|--:|--:|
| Raw (OpenML 1597) | 284,807 | 492 | 0.173% |
| Duplicates removed | 1,081 | 19 | - |
| Cleaned | 283,726 | 473 | 0.167% |
| Random split, train (each seed) | 226,980 | 378 | 0.167% |
| Random split, test (each seed) | 56,746 | 95 | 0.167% |
| Time split, train (first 1.5 days) | 191,528 | 359 | 0.187% |
| Time split, test (last 0.5 days) | 92,198 | 114 | 0.124% |

Table C2: Transaction amounts (\$), cleaned data.

| | Mean | Median | Max | Total |
|:--|--:|--:|--:|--:|
| Legit | 88.41 | 22.00 | 25,691 | 25.0M |
| Fraud | 123.87 | 9.82 | 2,126 | 58.6k |

# Appendix D: Full Results

Table D1: All 24 configurations on the real data. Mean $\pm$ 95% CI over 5 seeds on the random split; columns as in Table 1, plus CV AUPRC, fit time and score time per row.

| Method | CV AUPRC | Test AUPRC | ROC AUC | Recall | Cost (\$k) | Fit (s) | Score ($\mu$s/row) | Time split |
|:-----------------------|:-----:|:-----:|:----:|:-----:|:-----:|:---:|:---:|:---:|
| Logistic regression | .74 $\pm$ .02 | .73 $\pm$ .04 | .970 | .82 $\pm$ .04 | 3.6 $\pm$ 2.3 | 0.23 | 0.019 | .69 |
| \ \ + class weights | .72 $\pm$ .02 | .71 $\pm$ .06 | .973 | .80 $\pm$ .06 | 3.5 $\pm$ 2.4 | 0.33 | 0.028 | .73 |
| \ \ + SMOTE | .72 $\pm$ .02 | .72 $\pm$ .07 | .972 | .81 $\pm$ .06 | 3.5 $\pm$ 2.4 | 0.65 | 0.035 | .76 |
| \ \ + undersampling | .54 $\pm$ .06 | .60 $\pm$ .11 | .973 | .75 $\pm$ .07 | 3.7 $\pm$ 2.5 | 0.07 | 0.03 | .31 |
| \ \ + SMOTE + undersampling | .72 $\pm$ .02 | .72 $\pm$ .06 | .972 | .81 $\pm$ .06 | 3.5 $\pm$ 2.4 | 0.18 | 0.014 | .76 |
| LightGBM | .77 $\pm$ .02 | .75 $\pm$ .06 | .945 | .78 $\pm$ .04 | 4.7 $\pm$ 2.6 | 0.80 | 0.96 | .59 |
| \ \ + class weights | .84 $\pm$ .01 | .82 $\pm$ .06 | .971 | .84 $\pm$ .05 | 3.9 $\pm$ 2.3 | 0.85 | 0.88 | .79 |
| \ \ + SMOTE | .84 $\pm$ .01 | .83 $\pm$ .05 | .968 | .84 $\pm$ .05 | 3.5 $\pm$ 2.4 | 1.27 | 1.1 | .79 |
| \ \ + undersampling | .71 $\pm$ .02 | .72 $\pm$ .06 | .974 | .78 $\pm$ .03 | 3.8 $\pm$ 2.4 | 0.19 | 0.73 | .76 |
| \ \ + SMOTE + undersampling | .83 $\pm$ .01 | .80 $\pm$ .02 | .972 | .84 $\pm$ .04 | 3.6 $\pm$ 2.4 | 0.59 | 1.1 | .80 |
| Linear SVM | .76 $\pm$ .02 | .74 $\pm$ .05 | .960 | .82 $\pm$ .04 | 3.4 $\pm$ 2.3 | 0.29 | 0.024 | .80 |
| \ \ + class weights | .71 $\pm$ .02 | .70 $\pm$ .05 | .976 | .80 $\pm$ .05 | 3.6 $\pm$ 2.3 | 0.62 | 0.024 | .58 |
| kNN classifier | .81 $\pm$ .01 | .79 $\pm$ .03 | .907 | .81 $\pm$ .03 | 3.5 $\pm$ 2.4 | 0.08 | 73 | .75 |
| \ \ + SMOTE | .62 $\pm$ .02 | .61 $\pm$ .04 | .914 | .81 $\pm$ .03 | 3.8 $\pm$ 2.4 | 0.25 | 156 | .64 |
| ECOD | .26 $\pm$ .03 | .21 $\pm$ .03 | .930 | .31 $\pm$ .06 | 6.4 $\pm$ 2.6 | 0.75 | 17 | .06 |
| COPOD | .25 $\pm$ .02 | .20 $\pm$ .02 | .942 | .30 $\pm$ .03 | 6.2 $\pm$ 3.0 | 0.89 | 20 | .07 |
| Isolation forest | .17 $\pm$ .03 | .16 $\pm$ .04 | .946 | .23 $\pm$ .03 | 7.5 $\pm$ 2.6 | 0.20 | 2.5 | .03 |
| kNN detector | .07 $\pm$ .02 | .06 $\pm$ .01 | .943 | .04 $\pm$ .04 | 8.9 $\pm$ 2.9 | 0.02 | 72 | .05 |
| One-class SVM | .09 $\pm$ .02 | .08 $\pm$ .03 | .937 | .09 $\pm$ .15 | 8.9 $\pm$ 2.9 | 0.07 | 11 | .04 |
| ECOD, legit-only | .28 $\pm$ .03 | .25 $\pm$ .03 | .931 | .35 $\pm$ .05 | 6.6 $\pm$ 2.6 | 0.75 | 17 | .08 |
| COPOD, legit-only | .27 $\pm$ .02 | .24 $\pm$ .03 | .943 | .33 $\pm$ .05 | 6.0 $\pm$ 2.9 | 0.74 | 17 | .08 |
| Isolation forest, legit-only | .14 $\pm$ .07 | .11 $\pm$ .02 | .945 | .14 $\pm$ .06 | 8.1 $\pm$ 2.5 | 0.10 | 2.0 | .04 |
| kNN detector, legit-only | .20 $\pm$ .03 | .18 $\pm$ .03 | .957 | .20 $\pm$ .10 | 6.1 $\pm$ 2.1 | 0.02 | 76 | .09 |
| One-class SVM, legit-only | .25 $\pm$ .13 | .22 $\pm$ .09 | .943 | .31 $\pm$ .38 | 5.5 $\pm$ 1.8 | 0.07 | 10 | .06 |
