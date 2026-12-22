"""Bias test versus the injected signal strength: pull mean/width and the bias in r at several injected values."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import _plots
from ._common import StudyError, number_list, resolve_model, result, study, workspace_for
from .bias_test import bias_test

SERIES = ("pull_mean", "pull_width", "r_bias", "r_median", "pull_fit_mean", "pull_fit_width")


@study
def bias_scan(model, workdir, injected="0,1,2,5", fit_model="", toys=100, seed=123456, r_range=None, err_mode="asymmetric",
              gen_params="", fit_params="", gen_args="", fit_args="", extra_args="", freeze="", timeout=300, skip_bad_fits=2,
              poi="", other_pois="fix", jobs=1):
    """Bias test (`bias_test`) at each injected signal strength of the comma list `injected`, `jobs` points at a time.

    Figure bias_scan.png: pull mean (with its uncertainty; 0 expected), pull width (1 expected) and the mean fitted
    r minus the injected value, each against the injected r. Metadata: `points` (the per-point statistics) and the
    worst deviations `max_abs_pull_mean`, `max_abs_r_bias`, `max_pull_width_dev`."""
    values = number_list(injected)
    if not values:
        raise StudyError("injected must list at least one signal strength")
    if int(jobs) < 1:
        raise StudyError("jobs must be >= 1")
    gen = resolve_model(model, poi, other_pois)
    fit = resolve_model(fit_model, poi, other_pois) if fit_model else gen
    # one workspace per model, shared by the points (the study itself rebuilds one if its file is missing)
    scandir = os.path.join(workdir, "points")
    os.makedirs(scandir, exist_ok=True)
    gen_ws = workspace_for(gen, workdir, name="gen_model", timeout=timeout)
    fit_ws = gen_ws if fit is gen else workspace_for(fit, workdir, name="fit_model", timeout=timeout)

    def point(item):
        i, r_inj = item
        sub = os.path.join(scandir, f"inj_{i}_{r_inj:g}".replace(".", "p").replace("-", "m"))
        os.makedirs(sub, exist_ok=True)
        if gen_ws != gen.card:
            shutil.copy2(gen_ws, os.path.join(sub, "gen_model.root"))
        if fit is not gen and fit_ws != fit.card:
            shutil.copy2(fit_ws, os.path.join(sub, "fit_model.root"))
        res = bias_test(model, sub, fit_model=fit_model, toys=toys, seed=int(seed) + i, expect_signal=r_inj, r_range=r_range,
                        err_mode=err_mode, gen_params=gen_params, fit_params=fit_params, gen_args=gen_args, fit_args=fit_args,
                        extra_args=extra_args, freeze=freeze, timeout=timeout, skip_bad_fits=skip_bad_fits, poi=poi,
                        other_pois=other_pois)
        return r_inj, res

    with ThreadPoolExecutor(max_workers=int(jobs)) as pool:
        outcomes = list(pool.map(point, enumerate(values)))
    rows, errors, files = [], [], []
    for r_inj, res in outcomes:
        if res["status"] == "success":
            md = res["metadata"]
            rows.append({"injected": r_inj, **{k: md[k] for k in md if isinstance(md[k], (int, float)) and k != "elapsed"}})
            files += [f for f in res["files"] if f.endswith(".png")]
        else:
            errors.append(f"injected {r_inj:g}: {res['message']}")
    if not rows:
        raise StudyError("no injected value succeeded: " + "; ".join(errors[:2]))
    rows.sort(key=lambda r: r["injected"])
    x = np.array([r["injected"] for r in rows])
    plt = _plots.plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    g = lambda k: np.array([r.get(k, np.nan) for r in rows])
    axes[0].errorbar(x, g("pull_mean"), g("pull_mean_err"), fmt="o-", color=_plots.COLORS[0], capsize=3)
    axes[0].axhline(0., color="k", linestyle="--")
    axes[0].set_ylabel("pull mean")
    axes[1].errorbar(x, g("pull_width"), g("pull_width_err"), fmt="o-", color=_plots.COLORS[1], capsize=3)
    axes[1].axhline(1., color="k", linestyle="--")
    axes[1].set_ylabel("pull width")
    axes[2].errorbar(x, g("r_mean") - x, g("r_mean_err"), fmt="o-", color=_plots.COLORS[2], capsize=3)
    axes[2].axhline(0., color="k", linestyle="--")
    axes[2].set_ylabel(f"mean fitted {fit.poi} $-$ injected")
    for ax in axes:
        ax.set_xlabel(f"injected {fit.poi}")
    fig.tight_layout()
    fig_path = _plots.save(fig, workdir, "bias_scan")
    meta = {"injected": [r["injected"] for r in rows], "points": rows, "poi": fit.poi, "n_points": len(rows),
            "n_failed": len(values) - len(rows), "errors": errors, "toys": int(toys),
            "max_abs_pull_mean": float(np.nanmax(np.abs(g("pull_mean")))),
            "max_abs_r_bias": float(np.nanmax(np.abs(g("r_mean") - x))),
            "max_pull_width_dev": float(np.nanmax(np.abs(g("pull_width") - 1.)))}
    msg = (f"{len(rows)}/{len(values)} injected values: max |pull mean| {meta['max_abs_pull_mean']:.3f}, "
           f"pull width within {meta['max_pull_width_dev']:.3f} of 1, max |bias in {fit.poi}| {meta['max_abs_r_bias']:.3g}")
    return result("success", msg + (f" ({len(errors)} failed)" if errors else ""), files=[fig_path] + files, **meta)
