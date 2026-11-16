"""PR curves from the test scores the harness saves in results/scores/."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from .harness import RESULTS_DIR


def plot_pr_curves(curves, title="", out=None, ax=None, chance=True):
    """curves: {label: path to a saved .npz} (or a dict with arrays y and s).
    Draws one PR curve per method on shared axes, plus the random-scorer
    floor (precision = fraud rate) unless chance=False."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    pi = None
    for label, src in curves.items():
        d = np.load(src) if isinstance(src, (str, Path)) else src
        y, s = d["y"], d["s"]
        p, r, _ = precision_recall_curve(y, s)
        ax.step(r, p, where="post",
                label=f"{label} (AP = {average_precision_score(y, s):.3f})")
        pi = y.mean()
    if chance and pi is not None:
        ax.axhline(pi, color="gray", ls="--", lw=1, label=f"chance level (π = {pi:.4f})")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
           title=title)
    ax.legend(fontsize=8, loc="best")
    if out is not None:
        out = Path(out)
        if not out.is_absolute():
            out = RESULTS_DIR / "figures" / out
        out.parent.mkdir(parents=True, exist_ok=True)
        ax.figure.savefig(out, dpi=200, bbox_inches="tight")
    return ax
