"""Signal-strength bias test: toys from one model, fit with another (or the same: a closure test)."""

import math
import os

import numpy as np

from .. import runner
from . import _bias_plot
from ._common import (BASE_BIAS_OPTIONS, apply_extra, StudyError, expect_args, freeze_args, need_ok, poi_sets, resolve_model, result,
                      set_args, split_args, study, workspace_for)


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
              gen_params="", fit_params="", gen_args="", fit_args="", extra_args="", freeze="", timeout=300, skip_bad_fits=2,
              poi="", other_pois="fix"):
    """Generate `toys` toys from `model` (at `expect_signal`), fit them with `fit_model` (default: the same model).

    Reports the pull (r - r_true)/error mean and width (`pull_mean`, `pull_width`, and the Gaussian-fit `pull_fit_*`), the
    bias in r (`r_bias`, `r_median`, the 68%/95% quantiles of the fitted r) and writes bias_test.png: the same content as
    mumep_ana's plot_combine_fits.C. skip_bad_fits as there: 0 = all fits, 1 = also drop fits with asymmetric errors
    (ratio > 2), 2 = also drop failed fits. Models with several POIs: `poi` selects the one tested."""
    if int(toys) <= 0:
        raise StudyError("toys must be positive")
    if int(skip_bad_fits) not in (0, 1, 2):
        raise StudyError("skip_bad_fits must be 0, 1 or 2")
    gen = resolve_model(model, poi, other_pois)
    fit = resolve_model(fit_model, poi, other_pois) if fit_model else gen
    gen_ws = workspace_for(gen, workdir, name="gen_model", timeout=timeout)
    fit_ws = gen_ws if fit is gen else workspace_for(fit, workdir, name="fit_model", timeout=timeout)
    rr = abs(float(r_range)) if r_range else max(abs(fit.poi_range[1]), 1.) * 1.0
    # r is in units of each model's signal normalization: both models are assumed to share them (as the same builder
    # with different parameters would); otherwise express expect_signal in the fit model's units.
    gargs = ["-t", str(int(toys)), "--saveToys"] + expect_args(gen, expect_signal) + ["-s", str(int(seed))]
    gargs += set_args(poi_sets(gen, expect_signal), gen_params)
    gargs = apply_extra(gargs + freeze_args(gen, ""), split_args(gen_args) + split_args(extra_args))
    g = runner.run_combine(gen_ws, "GenerateOnly", gargs, "bias_gen", workdir, timeout)
    need_ok(g, "toy generation")
    n_toys_file = runner.count_toys(g.root_file)
    fargs = [f"--toysFile={g.root_file}", "-t", str(int(toys)), "-s", str(int(seed)), "--rMin", repr(-rr), "--rMax", repr(rr),
             "--skipBOnlyFit"] + BASE_BIAS_OPTIONS
    if len(fit.pois) > 1:
        fargs += ["--redefineSignalPOIs", fit.poi]
    fargs += set_args(poi_sets(fit, None), fit_params)
    fargs = apply_extra(fargs + freeze_args(fit, freeze), split_args(fit_args) + split_args(extra_args))
    f = runner.run_combine(fit_ws, "FitDiagnostics", fargs, "bias_fit", workdir, timeout)
    need_ok(f, "toy fits")
    fd = os.path.join(workdir, "fitDiagnostics.bias_fit.root")
    if not os.path.isfile(fd):
        raise StudyError(f"fit diagnostics file {fd} was not created; see {f.log_path}")
    tree = runner.parse_fit_diagnostics_trees(fd)
    if fit.poi not in tree:
        raise StudyError(f"no tree_fit_sb with {fit.poi} in {fd}")
    stats, pull, rgood = _bias_plot.analyze_toys(tree, float(expect_signal), fit.poi, err_mode, int(skip_bad_fits), -rr, rr)
    if not stats or stats["n_good"] < 2:
        raise StudyError(f"too few good fits ({stats.get('n_good', 0)}/{len(tree[fit.poi])}); see {f.log_path}")
    stats.update(n_toys_generated=n_toys_file, err_mode=err_mode, skip_bad_fits=int(skip_bad_fits), poi=fit.poi,
                 other_pois=fit.other_pois)
    path = _bias_plot.plot_bias(stats, rgood, pull, workdir, "bias_test", fit.poi)
    msg = (f"{stats['n_good']}/{stats['n_toys']} good fits: pull mean {stats['pull_mean']:.3f} +- {stats['pull_mean_err']:.3f}, "
           f"width {stats['pull_width']:.3f} +- {stats['pull_width_err']:.3f}, bias in {fit.poi} {stats['r_bias']:.3g}")
    return result("success", msg, files=[path, fd, g.root_file, g.log_path, f.log_path], **stats)
