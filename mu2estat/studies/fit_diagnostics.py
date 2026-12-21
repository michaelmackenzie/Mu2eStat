"""Signal+background fit with Combine FitDiagnostics: pre-/post-fit stacks per channel and the nuisance pulls."""

import json
import os

from .. import runner
from ._common import apply_extra, fit_options, freeze_args, need_ok, poi_args, resolve_model, result, split_args, study, workspace_for


def _fit_summary(fd_path, poi):
    """(r, err_lo, err_hi, fit_status, pulls, parsed) of a FitDiagnostics output; missing values are None."""
    fd = runner.parse_fit_diagnostics(fd_path, poi=poi)
    tree = fd.get("fit_sb", {})
    best = fd.get("poi", {}).get(poi, {})
    r = tree.get(poi, best.get("value"))
    sym = best.get("error")
    lo = abs(tree.get(poi + "LoErr", 0.)) or abs(best.get("lo") or 0.) or sym
    hi = abs(tree.get(poi + "HiErr", 0.)) or abs(best.get("hi") or 0.) or sym
    status = tree.get("fit_status", fd.get("fit_s", {}).get("status"))
    status = None if status is None else int(status)
    return r, lo, hi, status, fd.get("pulls", {}), fd


@study
def fit_diagnostics(model, workdir, signal_strength=1.0, data="asimov", r_min=None, r_max=None, freeze="", set_parameters="",
                    extra_args="", timeout=300):
    """Signal+background fit (Combine FitDiagnostics --saveShapes --saveWithUncertainties) to Asimov data with
    `signal_strength` signal (-t -1 --expectSignal) or to the data in the card, then the figures: the pre-fit and post-fit
    stack of each channel (`figures/postfit`, `figures/postfit_log`: mu2ecombine.plots.plot_fitdiagnostics, which needs the
    model.json of a mu2ecombine model directory) and the nuisance pulls `figures/nuisance_pulls.png`
    ((theta - theta0)/sigma_pre with the post-fit uncertainty sigma_post/sigma_pre, and sigma_post/sigma_pre; only nuisances
    with a prefit constraint are drawn). Metrics: r_fit, r_err_lo, r_err_hi (positive magnitudes), fit_status (0 = good) and
    n_nuisances (floating parameters of the fit other than the POI, including unconstrained ones). A figure failure does
    not fail the task: it is listed in `figure_warnings`."""
    info = resolve_model(model)
    if data not in ("asimov", "observed"):
        raise ValueError(f"data must be asimov or observed, not {data!r}")
    ws = workspace_for(info, workdir, timeout=timeout)
    args = fit_options(info, accuracy=False) + poi_args(info, r_min=r_min, r_max=r_max) + ["--saveShapes", "--saveWithUncertainties"]
    if data == "asimov":
        args += ["-t", "-1", "--expectSignal", repr(float(signal_strength))]
    if set_parameters:
        args += ["--setParameters", set_parameters]
    args = apply_extra(args + freeze_args(info, freeze), split_args(extra_args))
    r = need_ok(runner.run_combine(ws, "FitDiagnostics", args, "fit_diagnostics", workdir, timeout), "combine FitDiagnostics")
    fd_path = os.path.join(workdir, "fitDiagnostics.fit_diagnostics.root")
    if not os.path.isfile(fd_path):
        return result("error", f"FitDiagnostics wrote no {fd_path}; see {r.log_path}")
    r_fit, lo, hi, status, pulls, fd = _fit_summary(fd_path, info.poi)
    meta = dict(r_fit=r_fit, r_err_lo=lo, r_err_hi=hi, fit_status=status, n_nuisances=len(pulls), data=data, poi=info.poi,
                signal_strength=signal_strength if data == "asimov" else None, elapsed=r.elapsed,
                fit_b_status=fd.get("fit_b", {}).get("status"),
                unconstrained=sorted(n for n, p in pulls.items() if not (p.get("prefit_error") or 0) > 0))
    files, figures, warnings = [r.log_path, fd_path], [], []
    figdir = os.path.join(workdir, "figures")
    os.makedirs(figdir, exist_ok=True)
    try:
        from mu2ecombine.plots import plot_fitdiagnostics
        for sub, logy in (("postfit", False), ("postfit_log", True)):
            plot_fitdiagnostics(fd_path, info.directory, os.path.join(figdir, sub), logy=logy)
            d = os.path.join(figdir, sub)
            figures += sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".png"))
    except Exception as e:
        warnings.append(f"post-fit figures: {type(e).__name__}: {e}")
    try:
        from ._pulls import plot_pulls
        path = os.path.join(figdir, "nuisance_pulls.png")
        if plot_pulls(pulls, path, _label(info)):
            figures.append(path)
    except Exception as e:
        warnings.append(f"pull figure: {type(e).__name__}: {e}")
    meta.update(figures=figures)
    if warnings:
        meta["figure_warnings"] = warnings
    shown = f"r = {r_fit:.4g} -{lo:.3g} +{hi:.3g}" if None not in (r_fit, lo, hi) else f"r = {r_fit}"
    return result("success", f"{shown}, fit status {status}, {len(pulls)} nuisances, {len(figures)} figures in {figdir}"
                  + ("; WARNING: " + "; ".join(warnings) if warnings else ""), files=files + figures, **meta)


def _label(info):
    """(left, right) figure header from the model directory's config_builder.json, if there is one."""
    try:
        with open(os.path.join(info.directory, "config_builder.json")) as f:
            cb = json.load(f)
        return cb.get("name"), (cb.get("poi_reference") or {}).get("label")
    except (OSError, ValueError):
        return None
