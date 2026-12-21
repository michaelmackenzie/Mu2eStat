"""Signal-strength bias test: toys from one model, fit with another (or the same: a closure test)."""

import math
import os

import numpy as np

from .. import runner
from . import _plots
from ._common import (BASE_BIAS_OPTIONS, apply_extra, StudyError, freeze_args, need_ok, resolve_model, result, split_args, study, workspace_for)


def pull_summary(tree, r_true, err_mode="asymmetric", good_status=(0,)):
    """Pull statistics from a tree_fit_sb tree (dict of arrays) for the true signal strength r_true.

    err_mode: 'asymmetric' (the error on the side of the true value: rLoErr when the fit is above it), 'hi', 'lo' or
    'symmetric' (rErr). Fits with a failed status or a non-positive error are dropped. Returns (stats, pull array, fitted r array): the stats
    hold the pull mean/width (and their uncertainties), the r mean/bias, and the counts."""
    r = np.asarray(tree["r"], dtype=float)
    status = np.asarray(tree.get("fit_status", np.zeros_like(r)))
    n_total = len(r)
    sym = np.asarray(tree.get("rErr", np.full_like(r, np.nan)), dtype=float)
    lo = np.abs(np.asarray(tree.get("rLoErr", sym), dtype=float))
    hi = np.abs(np.asarray(tree.get("rHiErr", sym), dtype=float))
    if err_mode == "symmetric":
        err = sym
    elif err_mode == "hi":
        err = hi
    elif err_mode == "lo":
        err = lo
    else:
        err = np.where(r > r_true, lo, hi)
    good = np.isin(status, good_status) & np.isfinite(r) & np.isfinite(err) & (err > 0)
    n = int(good.sum())
    out = {"n_toys": n_total, "n_good": n, "r_true": r_true}
    if n < 2:
        return {**out, "pull_mean": float("nan"), "pull_width": float("nan")}, np.array([]), np.array([])
    pull = (r[good] - r_true) / err[good]
    out.update(pull_mean=float(pull.mean()), pull_width=float(pull.std(ddof=1)),
               pull_mean_err=float(pull.std(ddof=1) / math.sqrt(n)), pull_width_err=float(pull.std(ddof=1) / math.sqrt(2 * (n - 1))),
               r_mean=float(r[good].mean()), r_bias=float(r[good].mean() - r_true), r_std=float(r[good].std(ddof=1)),
               r_err_mean=float(err[good].mean()))
    return out, pull, r[good]


@study
def bias_test(model, workdir, fit_model="", toys=100, seed=123456, expect_signal=0., r_range=None, err_mode="asymmetric",
              gen_params="", fit_params="", gen_args="", fit_args="", extra_args="", freeze="", timeout=300):
    """Generate `toys` toys from `model` (at `expect_signal`), fit them with `fit_model` (default: the same model).

    Reports the pull (r - r_true)/error mean and width: `pull_mean`, `pull_width`, `r_bias`."""
    if int(toys) <= 0:
        raise StudyError("toys must be positive")
    gen = resolve_model(model)
    fit = resolve_model(fit_model) if fit_model else gen
    gen_ws = workspace_for(gen, workdir, name="gen_model", timeout=timeout)
    fit_ws = gen_ws if fit is gen else workspace_for(fit, workdir, name="fit_model", timeout=timeout)
    rr = abs(float(r_range)) if r_range else max(abs(fit.poi_range[1]), 1.) * 1.0
    # r is in units of each model's signal normalization: both models are assumed to share them (as the same builder
    # with different parameters would); otherwise express expect_signal in the fit model's units.
    gargs = ["-t", str(int(toys)), "--saveToys", "--expectSignal", repr(float(expect_signal)), "-s", str(int(seed))]
    if gen_params:
        gargs += ["--setParameters", gen_params]
    gargs = apply_extra(gargs + freeze_args(gen, ""), split_args(gen_args) + split_args(extra_args))
    g = runner.run_combine(gen_ws, "GenerateOnly", gargs, "bias_gen", workdir, timeout)
    need_ok(g, "toy generation")
    n_toys_file = runner.count_toys(g.root_file)
    fargs = [f"--toysFile={g.root_file}", "-t", str(int(toys)), "-s", str(int(seed)), "--rMin", repr(-rr), "--rMax", repr(rr),
             "--skipBOnlyFit"] + BASE_BIAS_OPTIONS
    if fit_params:
        fargs += ["--setParameters", fit_params]
    fargs = apply_extra(fargs + freeze_args(fit, freeze), split_args(fit_args) + split_args(extra_args))
    f = runner.run_combine(fit_ws, "FitDiagnostics", fargs, "bias_fit", workdir, timeout)
    need_ok(f, "toy fits")
    fd = os.path.join(workdir, "fitDiagnostics.bias_fit.root")
    if not os.path.isfile(fd):
        raise StudyError(f"fit diagnostics file {fd} was not created; see {f.log_path}")
    tree = runner.parse_fit_diagnostics_trees(fd)
    if "r" not in tree:
        raise StudyError(f"no tree_fit_sb in {fd}")
    stats, pull, rgood = pull_summary(tree, float(expect_signal), err_mode)
    if stats["n_good"] < 2:
        raise StudyError(f"too few good fits ({stats['n_good']}/{stats['n_toys']}); see {f.log_path}")
    stats.update(n_toys_generated=n_toys_file, err_mode=err_mode, poi=fit.poi)
    fig, axes = _plots.plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(rgood, bins=30, color=_plots.COLORS[0])
    axes[0].axvline(expect_signal, color="k", linestyle="--", label="true")
    axes[0].set_xlabel(f"fitted {fit.poi}")
    axes[0].legend()
    axes[1].hist(pull, bins=30, color=_plots.COLORS[1], density=True)
    x = np.linspace(-4, 4, 200)
    axes[1].plot(x, np.exp(-x * x / 2) / math.sqrt(2 * math.pi), "k--", label="N(0,1)")
    axes[1].set_xlabel("pull")
    axes[1].set_title(f"mean {stats['pull_mean']:.2f} $\\pm$ {stats['pull_mean_err']:.2f}, width {stats['pull_width']:.2f}"
                      f" $\\pm$ {stats['pull_width_err']:.2f}", fontsize=12)
    axes[1].legend()
    fig.tight_layout()
    path = _plots.save(fig, workdir, "bias_test")
    msg = (f"{stats['n_good']}/{stats['n_toys']} good fits: pull mean {stats['pull_mean']:.3f} +- {stats['pull_mean_err']:.3f}, "
           f"width {stats['pull_width']:.3f} +- {stats['pull_width_err']:.3f}, bias in r {stats['r_bias']:.3g}")
    return result("success", msg, files=[path, fd, g.root_file, g.log_path, f.log_path], **stats)
