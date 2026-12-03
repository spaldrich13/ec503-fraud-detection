"""Figure 3: does the direction of the fraud shift change the detectors' results?

    python3 make_signs_figure.py

AUPRC vs fraud rate at delta = 3 for ECOD, COPOD and isolation forest.
Solid lines: every feature shifted up (the original synthetic data).
Dashed lines: random-sign shift (results/unsupervised_synt_signs.csv).
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from fraudlab.harness import RESULTS_DIR
from fraudlab.metrics import ci95

DETECTORS = {"ECOD": "C2", "COPOD": "C3", "IForest": "C4"}   # same colors as Figure 2


def load(filename):
    results = pd.read_csv(RESULTS_DIR / filename)
    results["d"] = results["dataset"].str.extract(r"gauss(\d+)d")[0].astype(int)
    results["fraud_rate"] = results["dataset"].str.extract(r"_pi([\d.]+)_")[0].astype(float)
    results["delta"] = results["dataset"].str.extract(r"delta([\d.]+)")[0].astype(float)
    return results


def figure3(delta=3):
    shifts = [("unsupervised_synt.csv", "-", "all features shifted up"),
              ("unsupervised_synt_signs.csv", "--", "random-sign shift")]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for filename, linestyle, _ in shifts:
        results = load(filename)
        results = results[results["delta"] == delta]
        for ax, d in zip(axes, [2, 30]):
            for method, color in DETECTORS.items():
                rows = results[(results["d"] == d) & (results["method"] == method)]
                rates, means, errors = [], [], []
                for rate, group in rows.groupby("fraud_rate"):
                    mean, half_width = ci95(group["test_auprc"])
                    rates.append(rate)
                    means.append(mean)
                    errors.append(half_width)
                ax.errorbar(rates, means, yerr=errors, fmt="s" + linestyle, color=color,
                            capsize=3)

    for ax, d in zip(axes, [2, 30]):
        ax.set_xscale("log")
        ax.set_title(f"{d} features, mean separation delta = {delta}")
        ax.set_xlabel("Fraud rate")
    axes[0].set_ylabel("Test AUPRC (mean ± 95% CI, 5 seeds)")
    axes[0].set_ylim(0, 1)

    handles = [Line2D([], [], color=color, marker="s", label=method)
               for method, color in DETECTORS.items()]
    handles += [Line2D([], [], color="gray", linestyle=ls, label=label)
                for _, ls, label in shifts]
    axes[1].legend(handles=handles, fontsize=8)

    out = RESULTS_DIR / "figures" / "fig3_shift_direction.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"Saved {out}")


if __name__ == "__main__":
    figure3()
