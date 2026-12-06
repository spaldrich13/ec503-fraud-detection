"""Figures for the reports, made from results that are already saved.

    python3 make_figures.py

Figure 1: precision-recall curves on the real data (seed 0), both families.
Figure 2: AUPRC vs fraud rate on the synthetic data (delta = 3), both families.
Figures 4-6: imbalance fixes, random vs time split, detectors vs supervised.
Figures are saved to results/figures/, and the presentation versions (bigger
text, no plot titles) to results/figures/slides/.
"""
import matplotlib.pyplot as plt
import pandas as pd

from fraudlab.harness import RESULTS_DIR
from fraudlab.metrics import ci95
from fraudlab.plots import plot_pr_curves

# Methods shown in both figures: the best and simplest of each family
SUPERVISED = ["logreg", "lgbm+smote"]
UNSUPERVISED = ["ECOD", "COPOD", "IForest"]

# Plain names used in every figure, so the slides and report use the same terms
NAMES = {"logreg": "logistic regression", "svm": "linear SVM", "knn": "kNN classifier",
         "lgbm": "LightGBM", "ECOD": "ECOD", "COPOD": "COPOD", "IForest": "isolation forest",
         "kNN": "kNN detector", "OCSVM": "one-class SVM"}
FIXES = {"weights": "class weights", "smote": "SMOTE", "under": "undersampling",
         "smote+under": "SMOTE + undersampling"}


def plain_name(method):
    """e.g. "lgbm+smote" -> "LightGBM + SMOTE", "ECOD+legit" -> "ECOD, legit-only"."""
    model, _, fix = method.partition("+")
    if fix == "":
        return NAMES[model]
    if fix == "legit":
        return NAMES[model] + ", legit-only"
    return NAMES[model] + " + " + FIXES[fix]


def figure1():
    """PR curves on the real data, using the saved test scores from seed 0."""
    scores = RESULTS_DIR / "scores"
    curves = {plain_name(name): scores / f"creditcard_random_{name}_seed0.npz"
              for name in SUPERVISED + UNSUPERVISED}
    # No chance line: at a fraud rate of 0.0017 it sits on the x-axis
    plot_pr_curves(curves, title="Real data, random split (seed 0)", out="fig1_pr_real.png",
                   chance=False)


def figure2(delta=3):
    """AUPRC vs fraud rate on the synthetic data, one panel per dimension."""
    files = [RESULTS_DIR / "supervised_synt.csv", RESULTS_DIR / "unsupervised_synt.csv"]
    results = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)

    # The dataset name holds the settings, e.g. "gauss30d_pi0.001_delta3"
    results["d"] = results["dataset"].str.extract(r"gauss(\d+)d")[0].astype(int)
    results["fraud_rate"] = results["dataset"].str.extract(r"_pi([\d.]+)_")[0].astype(float)
    results["delta"] = results["dataset"].str.extract(r"delta([\d.]+)")[0].astype(float)
    results = results[results["delta"] == delta]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, d in zip(axes, [2, 30]):
        for method in SUPERVISED + UNSUPERVISED:
            rows = results[(results["d"] == d) & (results["method"] == method)]
            if rows.empty:
                continue                     # e.g. unsupervised results not run yet
            rates, means, errors = [], [], []
            for rate, group in rows.groupby("fraud_rate"):
                mean, half_width = ci95(group["test_auprc"])
                rates.append(rate)
                means.append(mean)
                errors.append(half_width)
            style = "-o" if method in SUPERVISED else "--s"
            ax.errorbar(rates, means, yerr=errors, fmt=style, capsize=3,
                        label=plain_name(method))

        rates = sorted(results["fraud_rate"].unique())
        ax.plot(rates, rates, ":", color="gray", label="chance level (= fraud rate)")
        ax.set_xscale("log")
        ax.set_title(f"{d} features, mean separation delta = {delta}")
        ax.set_xlabel("Fraud rate")
    axes[0].set_ylabel("Test AUPRC (mean ± 95% CI, 5 seeds)")
    axes[0].set_ylim(0, 1)
    axes[1].legend(fontsize=8)

    out = RESULTS_DIR / "figures" / "fig2_auprc_vs_fraud_rate.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")


# ---- Figures 4-6: real data, every method ----------------------------------

def load_real(split):
    """All saved real-data results for one split ("random" or "time")."""
    names = {"random": ["supervised_real", "unsupervised_real", "unsupervised_real_more"],
             "time": ["supervised_time", "unsupervised_time"]}[split]
    files = [RESULTS_DIR / f"{name}.csv" for name in names]
    return pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)


def mean_and_ci(results, method):
    """Test AUPRC of one method: mean and 95% CI half-width over its seeds."""
    return ci95(results.loc[results["method"] == method, "test_auprc"])


def save(fig, filename):
    out = RESULTS_DIR / "figures" / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")


def figure4(slides=False):
    """G2: every imbalance fix for every supervised model (random split, 5 seeds)."""
    results = load_real("random")
    groups = {                               # model -> its configurations, top to bottom
        "Logistic regression": ["logreg", "logreg+weights", "logreg+smote",
                                "logreg+under", "logreg+smote+under"],
        "LightGBM": ["lgbm", "lgbm+weights", "lgbm+smote", "lgbm+under", "lgbm+smote+under"],
        "Linear SVM": ["svm", "svm+weights"],
        "kNN classifier": ["knn", "knn+smote"],
    }

    fig, ax = plt.subplots(figsize=(7, 7) if slides else (6.5, 5.5))
    labels, row = [], 0
    for color, (model, methods) in zip(["C0", "C1", "C2", "C3"], groups.items()):
        no_fix, _ = mean_and_ci(results, methods[0])
        top = row
        for method in methods:
            mean, half_width = mean_and_ci(results, method)
            ax.errorbar(mean, row, xerr=half_width, fmt="o", color=color, capsize=3)
            fix = method.split("+", 1)[1] if "+" in method else ""
            labels.append((row, FIXES.get(fix, "no fix")))
            row += 1
        # dotted line: this model with no fix, to compare the fixes against
        ax.plot([no_fix, no_fix], [top - 0.4, row - 0.6], ":", color=color)
        # model name at the left edge, on its "no fix" row (nothing is plotted there)
        ax.text(0.405, top, model, color=color, ha="left", va="center", fontweight="bold")
        row += 1                             # blank row between models

    ax.set_yticks([r for r, _ in labels], [fix for _, fix in labels])
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Test AUPRC (mean ± 95% CI, 5 seeds)")
    if not slides:                           # on a slide, the slide title says it
        ax.set_title("Imbalance fixes, real data, random split")
    ax.grid(axis="x", alpha=0.3)
    save(fig, ("slides/" if slides else "") + "fig4_imbalance_fixes.png")


def figure5(slides=False):
    """Random split (5 seeds) vs time split (one run) for the main methods."""
    random, time = load_real("random"), load_real("time")
    methods = ["logreg", "svm", "knn", "lgbm", "lgbm+weights", "lgbm+smote",
               "lgbm+smote+under",                                   # supervised
               "ECOD", "COPOD", "IForest", "kNN", "OCSVM",
               "ECOD+legit", "kNN+legit", "OCSVM+legit"]             # detectors

    fig, ax = plt.subplots(figsize=(7, 7) if slides else (6.5, 5.5))
    for row, method in enumerate(methods):
        mean, half_width = mean_and_ci(random, method)
        time_auprc = time.loc[time["method"] == method, "test_auprc"].mean()
        ax.plot([mean, time_auprc], [row, row], "-", color="lightgray", zorder=1)
        ax.errorbar(mean, row, xerr=half_width, fmt="o", color="C0", capsize=3,
                    label="random split (5 seeds)" if row == 0 else None)
        ax.plot(time_auprc, row, "D", color="C1", label="time split (1 run)" if row == 0 else None)

    ax.axhline(6.5, color="gray", lw=0.8)    # supervised above, detectors below
    ax.set_yticks(range(len(methods)), [plain_name(m) for m in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test AUPRC")
    if not slides:
        ax.set_title("Random split vs. time split, real data")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    save(fig, ("slides/" if slides else "") + "fig5_random_vs_time.png")


def figure6():
    """G1: detectors fit on all rows vs on legit rows only, against supervised."""
    results = load_real("random")
    detectors = ["ECOD", "COPOD", "IForest", "kNN", "OCSVM"]

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for row, method in enumerate(detectors):
        for offset, name, color, marker, text in [
                (-0.15, method, "C0", "o", "fit on all rows (no labels)"),
                (0.15, method + "+legit", "C1", "s", "fit on legit rows only (D0)")]:
            mean, half_width = mean_and_ci(results, name)
            ax.errorbar(mean, row + offset, xerr=half_width, fmt=marker, color=color,
                        capsize=3, label=text if row == 0 else None)

    best_name = "lgbm+smote"
    best, _ = mean_and_ci(results, best_name)
    ax.axvline(best, color="black", ls="--", lw=1,
               label=f"best supervised ({plain_name(best_name)}, {best:.2f})")
    ax.set_yticks(range(len(detectors)), [plain_name(m) for m in detectors], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Test AUPRC (mean ± 95% CI, 5 seeds)")
    ax.set_title("Detectors vs. the best supervised model, real data")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8, loc="center right")
    save(fig, "fig6_detectors_vs_supervised.png")


# ---- Slide-only visuals ------------------------------------------------------

def slide_metric():
    """ROC AUC vs AUPRC for the best detector and the best supervised model:
    ROC AUC makes them look the same, AUPRC does not."""
    results = load_real("random")
    methods = {"ECOD": "C2", "lgbm+smote": "C1"}          # same colours as Figure 1

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, (method, color) in enumerate(methods.items()):
        rows = results[results["method"] == method]
        values = [rows["test_roc_auc"].mean(), rows["test_auprc"].mean()]
        x = [0 + 0.38 * i, 1.2 + 0.38 * i]                # one bar per metric
        bars = ax.bar(x, values, width=0.36, color=color, label=plain_name(method))
        ax.bar_label(bars, fmt="%.2f", padding=3)

    ax.set_xticks([0.19, 1.39], ["ROC AUC", "AUPRC"])
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Test score (mean, 5 seeds)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", ncol=2, frameon=False)
    save(fig, "slides/metric_roc_vs_auprc.png")


def slide_dots():
    """1 red dot among 600 grey ones: the fraud rate (0.17%, about 1 in 600)."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i in range(600):
        row, col = divmod(i, 30)                          # 20 rows x 30 columns
        ax.plot(col, row, "o", markersize=7, color="C3" if i == 247 else "lightgray")
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "slides/fraud_rate_dots.png")


if __name__ == "__main__":
    figure1()
    figure2()
    figure4()
    figure5()
    figure6()

    # Presentation versions: bigger text for the projector
    with plt.rc_context({"font.size": 15}):
        figure4(slides=True)
        figure5(slides=True)
        slide_metric()
    slide_dots()
    print(f"Saved figures to {RESULTS_DIR / 'figures'}")
