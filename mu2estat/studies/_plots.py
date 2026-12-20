"""Small matplotlib helpers (Agg backend): inward ticks, no title, fixed canvas."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 13, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "legend.frameon": False, "mathtext.default": "regular",
})
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BAND_2, BAND_1 = "#FFDF00", "#00A86B"


def new_axes():
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.12, top=0.95)
    return fig, ax


def save(fig, directory, name):
    """Write <name>.png (and .pdf) in directory; returns the png path."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, name + ".png")
    fig.savefig(path, dpi=150)
    fig.savefig(os.path.join(directory, name + ".pdf"))
    plt.close(fig)
    return path


def limit_band(ax, x, rows, label="Median expected", unit=1.):
    """Median with the +-1, +-2 sigma bands; rows are dicts with limit_exp_* keys."""
    import numpy as np
    g = lambda k: np.array([r.get(k, float("nan")) for r in rows]) / unit
    ax.fill_between(x, g("limit_exp_m2"), g("limit_exp_p2"), color=BAND_2, edgecolor="none", label=r"Expected $\pm$2 s.d.")
    ax.fill_between(x, g("limit_exp_m1"), g("limit_exp_p1"), color=BAND_1, edgecolor="none", label=r"Expected $\pm$1 s.d.")
    ax.plot(x, g("limit_exp_0"), "k--", linewidth=2, label=label)
