"""Profile-likelihood scan of one model parameter (MultiDimFit grid), optionally with channels masked.

Any parameter of the workspace can be scanned (a nuisance, a rate parameter, the signal strength): the others float, or are
frozen or set with `freeze` / `set_parameters`. With `mask_channels` the listed channels are left out of the likelihood (Combine
channel masks), so the scan shows what the remaining channels constrain, e.g. a control region alone (freeze `r`). The fit is
on background-only Asimov data (`signal_strength` 0) or on the data in the card.
"""

import os

import numpy as np

from .. import runner
from . import _plots
from ._common import (SCALE_PARAMETER, StudyError, apply_extra, channel_masks, freeze_args, need_ok, resolve_model, result, split_args, split_list, study,
                      workspace_for)

SCAN_OPTIONS = ["--cminDefaultMinimizerStrategy=1"]
LEVELS = {"68": 1., "95": 3.84}      # 2 deltaNLL of the profile likelihood interval, one parameter


def interval(x, d2nll, level):
    """(low, high) where the curve 2*deltaNLL crosses `level` on either side of its minimum; None for an edge that is not
    crossed inside the scan range (the interval is open there)."""
    i = int(np.argmin(d2nll))
    lo = hi = None
    for j in range(i, 0, -1):
        if d2nll[j - 1] >= level > d2nll[j]:
            lo = float(x[j - 1] + (level - d2nll[j - 1]) * (x[j] - x[j - 1]) / (d2nll[j] - d2nll[j - 1]))
            break
    for j in range(i, len(x) - 1):
        if d2nll[j + 1] >= level > d2nll[j]:
            hi = float(x[j] + (level - d2nll[j]) * (x[j + 1] - x[j]) / (d2nll[j + 1] - d2nll[j]))
            break
    return lo, hi


def read_grid(path, parameter):
    """(parameter values sorted, 2*deltaNLL relative to the lowest point) of a MultiDimFit grid file."""
    m = runner.parse_multidimfit(path)
    g = {k: v[1:] for k, v in m["grid"].items()}          # the first row is the global best fit, not a grid point
    if parameter not in g:
        raise StudyError(f"{path} has no branch '{parameter}'")
    order = np.argsort(g[parameter])
    x, y = g[parameter][order], 2. * g["deltaNLL"][order]
    return x, y - y.min(), m["best"].get(parameter)


@study
def parameter_scan(model, workdir, parameter="", scan_min=None, scan_max=None, points=41, signal_strength=0., data="asimov",
                   mask_channels="", freeze="", set_parameters="", ranges="", extra_args="", timeout=600, plots=True):
    """MultiDimFit grid scan of `parameter` with the other parameters profiled (or frozen with `freeze`)."""
    info = resolve_model(model)
    if not parameter:
        raise StudyError("give parameter=<name of the parameter to scan>")
    if scan_min is None or scan_max is None or not scan_min < scan_max:
        raise StudyError("give scan_min < scan_max (the scan range of the parameter)")
    t2w, masks = channel_masks(info, mask_channels)
    ws = workspace_for(info, workdir, name="model_masks" if t2w else "model", timeout=timeout, extra_options=t2w)
    sets = ([f"{info.poi}={float(signal_strength)!r}"] if data == "asimov" else []) + split_list(set_parameters) + masks
    scan_range = f"{parameter}={float(scan_min)!r},{float(scan_max)!r}"
    args = ["--algo", "grid", "--points", str(int(points)), "--setParameterRanges",
            ":".join([scan_range] + [x for x in str(ranges).split(":") if x]), *SCAN_OPTIONS]
    if parameter != info.poi:
        args += ["--redefineSignalPOIs", parameter, "-P", parameter, "--floatOtherPOIs", "1"]
    if data == "asimov":
        args += ["-t", "-1"]
    elif data != "observed":
        raise StudyError(f"data must be asimov or observed, not {data!r}")
    if sets:
        args += ["--setParameters", ",".join(sets)]
    args += freeze_args(info, freeze, fix_scale=parameter != SCALE_PARAMETER)   # yieldScale is degenerate with the rates: held fixed
    r = runner.run_combine(ws, "MultiDimFit", apply_extra(args, split_args(extra_args)), "parameter_scan", workdir, timeout)
    need_ok(r, f"MultiDimFit scan of {parameter}")
    x, d2 = read_grid(r.root_file, parameter)[:2]
    best = float(x[int(np.argmin(d2))])
    meta = {"parameter": parameter, "best": best, "n_points": int(len(x)), "masked_channels": split_list(mask_channels),
            "scan_min": float(scan_min), "scan_max": float(scan_max)}
    files = [r.root_file, r.log_path]
    for name, level in LEVELS.items():
        lo, hi = interval(x, d2, level)
        meta[f"lo{name}"], meta[f"hi{name}"] = lo, hi
        meta[f"err_lo{name}"] = None if lo is None else lo - best
        meta[f"err_hi{name}"] = None if hi is None else hi - best
    csv = os.path.join(workdir, "scan.csv")
    np.savetxt(csv, np.column_stack([x, d2]), delimiter=",", header=f"{parameter},2deltaNLL", comments="")
    files.append(csv)
    if plots:
        fig, ax = _plots.new_axes()
        ax.plot(x, d2, "o-", ms=3, color=_plots.COLORS[0])
        for level in LEVELS.values():
            ax.axhline(level, color="gray", ls="--", lw=0.8)
        ax.set_xlabel(parameter)
        ax.set_ylabel(r"$-2\Delta\ln L$")
        ax.set_ylim(0, max(6., min(float(d2.max()), 20.)))
        files.append(_plots.save(fig, workdir, "parameter_scan"))
    fmt = lambda v: "open" if v is None else f"{v:+.4g}"
    msg = (f"{parameter}: best {best:.4g}, 68% [{fmt(meta['err_lo68'])}, {fmt(meta['err_hi68'])}], "
           f"95% [{fmt(meta['err_lo95'])}, {fmt(meta['err_hi95'])}]"
           + (f" (channels masked: {', '.join(split_list(mask_channels))})" if mask_channels else ""))
    return result("success", msg, files=files, **meta)
