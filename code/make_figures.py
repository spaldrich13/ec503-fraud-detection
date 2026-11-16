"""Figures for the reports, made from results that are already saved.

    python3 make_figures.py

Figure 1: precision-recall curves on the real data (seed 0), both families.
Figure 2: AUPRC vs fraud rate on the synthetic data (delta = 3), both families.
Figures are saved to results/figures/.
"""
import matplotlib.pyplot as plt
import pandas as pd

from fraudlab.harness import RESULTS_DIR
from fraudlab.metrics import ci95
from fraudlab.plots import plot_pr_curves

# Methods shown in both figures: the best and simplest of each family
SUPERVISED = ["logreg", "lgbm+smote"]
UNSUPERVISED = ["ECOD", "COPOD", "IForest"]


def figure1():
    """PR curves on the real data, using the saved test scores from seed 0."""
    scores = RESULTS_DIR / "scores"
    curves = {name: scores / f"creditcard_random_{name}_seed0.npz"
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
            ax.errorbar(rates, means, yerr=errors, fmt=style, capsize=3, label=method)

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


if __name__ == "__main__":
    figure1()
    figure2()
    print(f"Saved figures to {RESULTS_DIR / 'figures'}")
