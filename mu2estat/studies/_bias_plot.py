"""Toy-fit analysis and figure of the bias tests, a port of mumep_ana's `tools/plot_combine_fits.C` (same selections,
statistics and figure content): the fitted signal strength with the central 68%/95% of the toys, the median and the true
value (left), and the pull histogram with the N(0, 1) reference and a Gaussian fit (right)."""

import math
import threading

import numpy as np

from . import _plots

R_QUANTILES = (0.005, 0.025, 0.16, 0.5, 0.84, 0.975, 0.995)
ERR_MODES = ("asymmetric", "symmetric", "hi", "lo")
PULL_BINS, PULL_RANGE = 40, 4.
_PLOT_LOCK = threading.Lock()   # matplotlib (mathtext parsing) is not thread-safe; bias_scan plots from worker threads


def _errors(tree, poi, err_mode, r, r_true):
    sym = np.abs(np.asarray(tree.get(poi + "Err", np.full_like(r, np.nan)), dtype=float))
    lo = np.abs(np.asarray(tree.get(poi + "LoErr", sym), dtype=float))
    hi = np.abs(np.asarray(tree.get(poi + "HiErr", sym), dtype=float))
    if err_mode == "symmetric":
        lo = hi = sym
    elif err_mode == "hi":
        lo = hi
    elif err_mode == "lo":
        hi = lo
    return lo, hi, (r > r_true)


def gauss_fit(values, bins=PULL_BINS, limit=PULL_RANGE):
    """Binned-likelihood Gaussian fit (constant, mean, sigma) of the histogram of `values` in [-limit, limit], like ROOT's
    `Fit("gaus", "LQ")`. Returns (mean, mean_err, sigma, sigma_err) or None (too few entries / no convergence)."""
    from scipy.optimize import minimize
    counts, edges = np.histogram(values, bins=bins, range=(-limit, limit))
    if counts.sum() < 10:
        return None
    centers = 0.5 * (edges[1:] + edges[:-1])

    def nll(p):
        a, mu, sg = p
        if a <= 0 or sg <= 0:
            return 1e30
        f = a * np.exp(-0.5 * ((centers - mu) / sg) ** 2)
        return float(np.sum(f - counts * np.log(np.maximum(f, 1e-300))))

    width = edges[1] - edges[0]
    x0 = [counts.max(), float(np.mean(values)), max(float(np.std(values)), 0.1)]
    res = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
    if not res.success:
        return None
    # Hessian by central differences -> parameter errors (HESSE-like)
    p, h = res.x, 1e-4 * np.maximum(np.abs(res.x), 1.)
    hess = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            def f(di, dj):
                q = p.copy()
                q[i] += di
                q[j] += dj
                return nll(q)
            hess[i, j] = (f(h[i], h[j]) - f(h[i], -h[j]) - f(-h[i], h[j]) + f(-h[i], -h[j])) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(hess)
        err = np.sqrt(np.abs(np.diag(cov)))
    except np.linalg.LinAlgError:
        return None
    del width
    return float(p[1]), float(err[1]), float(abs(p[2])), float(err[2])


def analyze_toys(tree, r_true, poi="r", err_mode="asymmetric", skip_bad_fits=0, r_min=None, r_max=None):
    """The statistics of plot_combine_fits.C for a toy-fit tree (dict of arrays: <poi>, <poi>Err, <poi>LoErr, <poi>HiErr,
    fit_status).

    skip_bad_fits: 0 = all fits; 1 = drop fits whose lower/upper errors differ by more than a factor 2; 2 = also drop fits
    with a non-zero fit status. The pull uses the error on the side facing the true value; toys whose error there is not
    usable (not positive, not finite, or reaching the fit range limit) stay in the r distribution but not in the pull.
    Returns (stats, r values, pulls); stats is empty if no fit is usable."""
    if err_mode not in ERR_MODES:
        raise ValueError(f"err_mode must be one of {ERR_MODES}, not {err_mode!r}")
    r_all = np.asarray(tree[poi], dtype=float)
    n_toys = len(r_all)
    status = np.asarray(tree.get("fit_status", np.zeros(n_toys)))
    lo, hi, above = _errors(tree, poi, err_mode, r_all, r_true)
    keep = np.ones(n_toys, dtype=bool)
    if skip_bad_fits > 0:
        pos = (lo > 0) & (hi > 0)
        ratio = np.where(pos, np.maximum(lo / np.where(hi > 0, hi, 1), hi / np.where(lo > 0, lo, 1)), 0.)
        keep &= ~(pos & (ratio > 2.))
    if skip_bad_fits > 1:
        keep &= status == 0
    n_skipped = int(n_toys - keep.sum())
    r = r_all[keep]
    lo, hi, above, status = lo[keep], hi[keep], above[keep], status[keep]
    if len(r) == 0:
        return {}, np.array([]), np.array([])
    rng = (r_max - r_min) if (r_min is not None and r_max is not None) else None
    tol = 1e-4 * rng if rng else 0.
    at_bound = 0
    if rng:
        at_bound = int(np.sum((r - r_min < tol) | (r_max - r < tol)))
    err = np.where(above, lo, hi)
    if rng and err_mode != "symmetric":
        at_edge = np.where(above, r - err - r_min < tol, r_max - (r + err) < tol)
    else:
        at_edge = np.zeros(len(r), dtype=bool)
    usable = np.isfinite(err) & (err > 0) & ~at_edge
    pull = (r[usable] - r_true) / err[usable]
    n_r, n_pull = len(r), len(pull)
    q = np.quantile(r, R_QUANTILES)
    r_std = float(r.std(ddof=1)) if n_r > 1 else 0.
    sigma68 = 0.5 * (q[4] - q[2])
    stats = {"n_toys": n_toys, "n_good": n_pull, "n_r": n_r, "n_pulls": n_pull, "n_skipped": n_skipped,
             "n_bad_err": int(n_r - n_pull), "n_r_at_bound": at_bound, "r_true": r_true,
             "r_median": float(q[3]), "r_q16": float(q[2]), "r_q84": float(q[4]), "r_q025": float(q[1]), "r_q975": float(q[5]),
             "r_mean": float(r.mean()), "r_mean_err": r_std / math.sqrt(n_r) if n_r else 0., "r_std": r_std,
             "r_bias": float(r.mean() - r_true), "r_median_bias_sigma68": float((q[3] - r_true) / sigma68) if sigma68 > 0 else 0.,
             "r_err_mean": float(err[usable].mean()) if n_pull else float("nan")}
    if n_pull >= 2:
        sd = float(pull.std(ddof=1))
        stats.update(pull_mean=float(pull.mean()), pull_width=sd, pull_mean_err=sd / math.sqrt(n_pull),
                     pull_width_err=sd / math.sqrt(2 * (n_pull - 1)), pull_median=float(np.median(pull)), pull_rms=sd)
        fit = gauss_fit(pull) if n_pull > 10 else None
        if fit:
            stats.update(pull_fit_mean=fit[0], pull_fit_mean_err=fit[1], pull_fit_width=fit[2], pull_fit_width_err=fit[3])
    else:
        stats.update(pull_mean=float("nan"), pull_width=float("nan"), pull_mean_err=float("nan"), pull_width_err=float("nan"))
    return stats, r, pull


def plot_bias(stats, r, pull, path_dir, name, poi="r"):
    """The two-panel figure of plot_combine_fits.C. Returns the png path."""
    with _PLOT_LOCK:
        return _plot_bias(stats, r, pull, path_dir, name, poi)


def _plot_bias(stats, r, pull, path_dir, name, poi):
    plt = _plots.plt
    r_true = stats["r_true"]
    qs = np.quantile(r, R_QUANTILES)
    x_lo, x_hi = min(qs[0], r_true), max(qs[6], r_true)
    pad = max(0.1 * (x_hi - x_lo), 1e-6)
    nb = max(10, min(50, int(math.sqrt(len(r)))))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    counts, edges, _ = ax.hist(r, bins=nb, range=(x_lo - pad, x_hi + pad), histtype="step", color="blue", linewidth=2.5, label="Toy fits")
    top = counts.max() if counts.max() > 0 else 1.
    ax.fill_betweenx([0, top], qs[1], qs[5], color="#ff9933", alpha=0.7, linewidth=0, label="95% of toys")
    ax.fill_betweenx([0, top], qs[2], qs[4], color="#7fcc66", alpha=0.7, linewidth=0, label="68% of toys")
    ax.axvline(r_true, color="red", linewidth=2.5, ymax=1 / 1.5, label=f"{poi}$_{{true}}$")
    ax.axvline(qs[3], color="black", linewidth=2.5, linestyle="--", ymax=1 / 1.5, label="Median")
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(k) for k in ("Toy fits", f"{poi}$_{{true}}$", "Median", "68% of toys", "95% of toys")]
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="upper left", fontsize=11)
    ax.set_ylim(0, 1.5 * top)
    ax.set_xlabel(f"fitted {poi}")
    ax.set_ylabel("N(toys)")
    ax.text(0.52, 0.97, "\n".join([f"N(toys) = {stats['n_r']}", f"Median = {qs[3]:.3g}  ({poi}$_{{true}}$ = {r_true:.3g})",
                                   f"68%: [{qs[2]:.3g}, {qs[4]:.3g}]", f"Mean = {stats['r_mean']:.3g} $\\pm$ {stats['r_mean_err']:.2g}"]),
            transform=ax.transAxes, va="top", fontsize=11)
    cts, pedges = np.histogram(pull, bins=PULL_BINS, range=(-PULL_RANGE, PULL_RANGE))
    centers = 0.5 * (pedges[1:] + pedges[:-1])
    bw = pedges[1] - pedges[0]
    ax2.errorbar(centers, cts, yerr=np.sqrt(cts), fmt="o", color="black", markersize=4, linewidth=1.5, label="Toy pulls")
    x = np.linspace(-PULL_RANGE, PULL_RANGE, 400)
    ax2.plot(x, len(pull) * bw * np.exp(-x * x / 2) / math.sqrt(2 * math.pi), color="gray", linestyle="--", linewidth=2, label="N(0, 1)")
    lines = []
    if "pull_fit_mean" in stats:
        m, s = stats["pull_fit_mean"], stats["pull_fit_width"]
        # amplitude of the binned fit = counts per bin at the peak; refit the constant analytically for the curve
        w = np.exp(-0.5 * ((centers - m) / s) ** 2)
        amp = cts.sum() / w.sum() if w.sum() > 0 else 0.
        ax2.plot(x, amp * np.exp(-0.5 * ((x - m) / s) ** 2), color="red", linewidth=2, label="Gaussian fit")
        lines += [f"Fit mean = {m:.3f} $\\pm$ {stats['pull_fit_mean_err']:.3f}", f"Fit width = {s:.3f} $\\pm$ {stats['pull_fit_width_err']:.3f}"]
    lines += [f"Median = {stats.get('pull_median', float('nan')):.3f}",
              f"Mean = {stats['pull_mean']:.3f}, RMS = {stats.get('pull_rms', float('nan')):.3f}"]
    ax2.set_ylim(0, 1.6 * max(cts.max(), 1))
    ax2.set_xlim(-PULL_RANGE, PULL_RANGE)
    ax2.set_xlabel(f"({poi} $-$ {poi}$_{{true}}$) / $\\sigma_{{{poi}}}$")
    ax2.set_ylabel("N(toys)")
    ax2.legend(loc="upper left", fontsize=11)
    ax2.text(0.52, 0.97, "\n".join(lines), transform=ax2.transAxes, va="top", fontsize=11)
    fig.tight_layout()
    return _plots.save(fig, path_dir, name)
