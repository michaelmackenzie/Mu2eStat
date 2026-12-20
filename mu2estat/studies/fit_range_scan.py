"""Expected limit versus the fit range of an observable, by narrowing a written model (mu2ecombine.narrow_model)."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import runner
from . import _plots
from ._common import StudyError, need_ok, number_list, resolve_model, result, split_list, study, workspace_for
from .limits import asymptotic_limits, mismatch_warning


@study
def fit_range_scan(model, workdir, channels="", low_edges="", high_edges="", cl=0.90, jobs=1, r_min=None, r_max=None,
                   set_parameters="", freeze="", extra_args="", timeout=300):
    """Asimov limit for each (low, high) range of the listed channels (default: the first channel).

    low_edges / high_edges: lists of range edges; every low < high combination is run (edges move to the nearest bin
    edges). The templates and fitted PDFs keep their full-range shapes (the model is not refit)."""
    from mu2ecombine.narrow import narrow_model

    info = resolve_model(model)
    if info.is_workspace or not os.path.isfile(os.path.join(info.directory, "model.json")):
        raise StudyError("fit_range_scan needs a model directory written by mu2ecombine (combined.txt and model.json)")
    names = split_list(channels) or list(info.channels)[:1]
    unknown = [c for c in names if c not in info.channels]
    if unknown:
        raise StudyError(f"unknown channels {unknown}; the model has {list(info.channels)}")
    lows, highs = number_list(low_edges), number_list(high_edges)
    if not lows or not highs:
        raise StudyError("give low_edges and high_edges (e.g. low_edges='100,101' high_edges='108,110')")
    ranges = [(lo, hi) for lo in lows for hi in highs if lo < hi]
    if not ranges:
        raise StudyError("no range has low < high")
    models_dir = os.path.join(workdir, "ranges")

    # narrowing uses ROOT, serially; each narrowed model then runs in its own Combine process
    prepared, errors = [], []
    for lo, hi in ranges:
        tag = f"{lo:g}_{hi:g}".replace(".", "p").replace("-", "m")
        out = os.path.join(models_dir, tag)
        try:
            used = narrow_model(info.directory, out, {c: (lo, hi) for c in names})
        except Exception as e:
            errors.append(f"[{lo:g}, {hi:g}]: narrowing failed: {e}")
            continue
        prepared.append((lo, hi, tag, out, used))

    def run_point(item):
        lo, hi, tag, out, used = item
        sub = resolve_model(out)
        try:
            ws = workspace_for(sub, os.path.join(models_dir, tag))
        except Exception as e:
            return item, None, [f"[{lo:g}, {hi:g}]: {e}"], None
        r, values = asymptotic_limits(sub, ws, f"range_{tag}", os.path.join(models_dir, tag), cl, "asimov", r_min, r_max, 0.,
                                      freeze, extra_args, set_parameters, timeout, extra=["--noFitAsimov"])
        if not r.ok or not values:
            return item, None, [f"[{lo:g}, {hi:g}]: combine failed ({r.error}); see {r.log_path}"], None
        return item, values, [], mismatch_warning(values, f"[{lo:g}, {hi:g}]: ")

    with ThreadPoolExecutor(max_workers=max(1, int(jobs))) as pool:
        outcomes = list(pool.map(run_point, prepared))
    rows, warnings = [], []
    for item, values, errs, warn in outcomes:
        errors += errs
        if warn:
            warnings.append(warn)
        if values:
            rows.append({"low": item[0], "high": item[1], **values})
    if not rows:
        return result("error", "no range succeeded: " + "; ".join(errors[:3]))
    best = min(rows, key=lambda r: r["limit_exp_0"])
    files = []
    fig, ax = _plots.new_axes()
    if len(lows) > 1 and len(highs) > 1:
        grid = np.full((len(lows), len(highs)), np.nan)
        for r in rows:
            grid[lows.index(r["low"]), highs.index(r["high"])] = r["limit_exp_0"]
        im = ax.imshow(grid, origin="lower", aspect="auto")
        ax.set_xticks(range(len(highs)), [f"{h:g}" for h in highs])
        ax.set_yticks(range(len(lows)), [f"{l:g}" for l in lows])
        ax.set_xlabel("Upper edge", loc="right")
        ax.set_ylabel("Lower edge", loc="top")
        fig.colorbar(im, ax=ax, label=f"Expected {int(round(100*cl))}% CL limit")
    else:
        key, axis = ("low", lows) if len(highs) == 1 else ("high", highs)
        rr = sorted(rows, key=lambda r: r[key])
        _plots.limit_band(ax, [r[key] for r in rr], rr)
        ax.set_xlabel(f"{'Lower' if key == 'low' else 'Upper'} edge", loc="right")
        ax.set_ylabel(f"Expected {int(round(100*cl))}% CL limit", loc="top")
        ax.legend()
    files.append(_plots.save(fig, workdir, "sensitivity_vs_fit_range"))
    meta = {"points": rows, "channels": names, "best_low": best["low"], "best_high": best["high"],
            "limit_exp_0_best": best["limit_exp_0"], "n_ranges": len(rows), "n_failed": len(ranges) - len(rows),
            "errors": errors, "warnings": warnings, "cl": cl,
            **{k: v for k, v in best.items() if k.startswith("limit_")}}
    return result("success", f"{len(rows)}/{len(ranges)} ranges; best [{best['low']:g}, {best['high']:g}]: "
                  f"expected limit {best['limit_exp_0']:.4g}", files=files, **meta)
