"""Expected limit versus exposure (livetime) scale factor, through the frozen `yieldScale` rate parameter.

mu2ecombine models declare `model.rate_param("yieldScale", processes="*")`: a normalization factor on every process
(signal and backgrounds). Each scan point sets it to the scale factor (and freezes it: floating it is degenerate with the
signal strength), so the limit is that of a data set with `scale` times the exposure. With `gen_model`, the background-only
Asimov data set is generated from that model at the same scale and fit with `model` (as in the mumep_ana study).
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import runner
from . import _plots
from ._common import (StudyError, SCALE_PARAMETER, fit_options, freeze_args, need_ok, number_list, poi_args, resolve_model, result,
                      study, workspace_for)
from .limits import asymptotic_limits, mismatch_warning


@study
def livetime_scan(model, workdir, scales="", min_scale=0.5, max_scale=2.0, step=0.5, gen_model="", cl=0.90, jobs=1,
                  nominal_weeks=1.0, reference_limit=0.0, r_min=None, r_max=None, set_parameters="", freeze="",
                  extra_args="", timeout=300, scale_parameter=SCALE_PARAMETER):
    """Limit vs livetime scale factor: scales="0.5,1,2" or min_scale/max_scale/step."""
    info = resolve_model(model)
    if scale_parameter not in info.rate_params:
        raise StudyError(f"the model has no '{scale_parameter}' rate parameter (add model.rate_param('{scale_parameter}', "
                         f"processes='*') in the builder); found: {', '.join(info.rate_params) or 'none'}")
    points = number_list(scales) or [float(s) for s in np.arange(min_scale, max_scale + step / 2., step)]
    if not points or min(points) <= 0:
        raise StudyError("scale factors must be positive")
    if int(jobs) < 1:
        raise StudyError("jobs must be >= 1")
    ws = workspace_for(info, workdir, timeout=timeout)
    gen_ws, gen_info = None, None
    if gen_model:
        gen_info = resolve_model(gen_model)
        gen_ws = workspace_for(gen_info, workdir, name="gen_model", timeout=timeout)
    scandir = os.path.join(workdir, "scan")

    def point(scale):
        tag = f"livetime_{scale:.4f}".replace(".", "p")
        setp = ",".join(p for p in (f"{scale_parameter}={scale}", set_parameters) if p)
        extra = []
        if gen_ws:
            g = runner.run_combine(gen_ws, "GenerateOnly", ["-t", "-1", "--expectSignal", "0", "--saveToys", "-s", "123456",
                                   "--setParameters", ",".join(p for p in (f"{scale_parameter}={scale}",) if p),
                                   "--freezeParameters", scale_parameter], tag + "_gen", scandir, timeout)
            if not g.ok:
                return scale, None, [f"scale {scale:g}: data generation failed ({g.error}); see {g.log_path}"], []
            extra = [f"--toysFile={g.root_file}"]
        r, values = asymptotic_limits(info, ws, tag, scandir, cl, "asimov", r_min, r_max, 0., freeze, extra_args, setp, timeout,
                                      extra=extra)
        if not r.ok or not values:
            return scale, None, [f"scale {scale:g}: combine failed ({r.error}); see {r.log_path}"], []
        warn = mismatch_warning(values, f"scale {scale:g}: ")
        return scale, values, [], [warn] if warn else [], [r.log_path, r.root_file]

    with ThreadPoolExecutor(max_workers=int(jobs)) as pool:
        outcomes = list(pool.map(point, points))
    rows, errors, warnings, files = [], [], [], []
    for out in outcomes:
        scale, values, errs, warns = out[:4]
        errors += errs
        warnings += warns
        if values:
            rows.append({"scale": scale, "weeks": scale * nominal_weeks, **values})
            files += out[4]
    if not rows:
        return result("error", "no scan point succeeded: " + "; ".join(errors[:3]), files=[])
    rows.sort(key=lambda r: r["scale"])
    x = np.array([r["weeks"] for r in rows])
    figs = []
    for log in (False, True):
        fig, ax = _plots.new_axes()
        _plots.limit_band(ax, x, rows)
        ax.axvline(nominal_weeks, color="#555555", linestyle=":", linewidth=1.8, label="Nominal")
        ax.set_xlabel("Exposure [weeks]" if nominal_weeks != 1.0 else "Exposure scale factor", loc="right")
        ax.set_ylabel(f"Expected {int(round(100*cl))}% CL upper limit", loc="top")
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.legend(loc="upper right")
        figs.append(_plots.save(fig, workdir, "sensitivity_vs_livetime" + ("_log" if log else "")))
    nominal = min(rows, key=lambda r: abs(r["scale"] - 1.))
    meta = {"scales": [r["scale"] for r in rows], "limits_exp_0": [r["limit_exp_0"] for r in rows], "points": rows,
            "cl": cl, "nominal_scale": nominal["scale"], "n_points": len(rows), "n_failed": len(points) - len(rows),
            "errors": errors, "warnings": warnings,
            **{k: v for k, v in nominal.items() if k.startswith("limit_")}}
    if reference_limit:
        meta["improvement"] = reference_limit / nominal["limit_exp_0"]
    msg = f"{len(rows)}/{len(points)} points; expected limit at scale {nominal['scale']:g}: {nominal['limit_exp_0']:.4g}"
    return result("success", msg + (f" ({len(errors)} failed)" if errors else ""),
                  files=figs + files, **meta)
