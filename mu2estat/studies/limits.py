"""Upper limits: Asimov (background-only expectation), blind, or observed; CL configurable (default 0.90)."""

import os

from .. import runner
from ._common import (MAX_ASIMOV_MISMATCH, apply_extra, fit_options, freeze_args, need_ok, poi_args, resolve_model, result, split_args,
                      study, workspace_for)

LIMIT_KEYS = ("limit_obs", "limit_exp_m2", "limit_exp_m1", "limit_exp_0", "limit_exp_p1", "limit_exp_p2")


def asymptotic_limits(info, ws, name, workdir, cl=0.90, data="asimov", r_min=None, r_max=None, expect_signal=0.,
                      freeze="", extra_args="", set_parameters="", timeout=300, extra=()):
    """One AsymptoticLimits run. Returns (CombineResult, {limit_obs, limit_exp_*}); the dict is empty on failure.

    data: 'asimov' (-t -1 at expect_signal; the observed limit is then the median expected limit), 'blind'
    (--run blind: expected only) or 'observed' (the data in the card)."""
    args = ["--cl", repr(float(cl))] + poi_args(info, r_min, r_max) + fit_options(info)
    if data == "asimov":
        args += ["-t", "-1", "--expectSignal", repr(float(expect_signal))]
    elif data == "blind":
        args += ["--run", "blind"]
    elif data != "observed":
        raise ValueError(f"data must be asimov, blind or observed, not {data!r}")
    sets = [s for s in (set_parameters,) if s]
    args += (["--setParameters", ",".join(sets)] if sets else [])
    args = apply_extra(args + freeze_args(info, freeze) + list(extra), split_args(extra_args))
    r = runner.run_combine(ws, "AsymptoticLimits", args, name, workdir, timeout)
    values = {}
    if r.ok:
        try:
            values = {f"limit_{k}": v for k, v in runner.parse_asymptotic_limits(r.root_file).items()}
        except Exception as e:
            r.error = f"cannot read {r.root_file}: {type(e).__name__}: {e}"
    return r, values


def mismatch_warning(values, label=""):
    """Warning if the Asimov observed limit differs from the median of the bands by more than 5%."""
    obs, med = values.get("limit_obs"), values.get("limit_exp_0")
    if obs and med and abs(obs / med - 1.) > MAX_ASIMOV_MISMATCH:
        return f"{label}Asimov limit {obs:.4g} differs from the median of the bands {med:.4g} by more than {100*MAX_ASIMOV_MISMATCH:.0f}%"
    return None


@study
def limits(model, workdir, cl=0.90, data="asimov", r_min=None, r_max=None, expect_signal=0., freeze="",
           set_parameters="", extra_args="", timeout=300):
    """Expected and observed upper limits on the signal strength."""
    info = resolve_model(model)
    ws = workspace_for(info, workdir, timeout=timeout)
    r, values = asymptotic_limits(info, ws, "limits", workdir, cl, data, r_min, r_max, expect_signal, freeze, extra_args,
                                  set_parameters, timeout)
    need_ok(r, "combine AsymptoticLimits")
    if not values:
        return result("error", f"no limits in {r.root_file}", files=[r.log_path])
    warn = mismatch_warning(values) if data == "asimov" else None
    msg = f"{int(round(100*cl))}% CL limit on {info.poi}: expected {values.get('limit_exp_0', float('nan')):.4g}"
    if "limit_obs" in values:
        msg += f", {'Asimov' if data == 'asimov' else 'observed'} {values['limit_obs']:.4g}"
    return result("success", msg + (f" (warning: {warn})" if warn else ""), files=[r.root_file, r.log_path],
                  cl=cl, data=data, poi=info.poi, elapsed=r.elapsed, warnings=[warn] if warn else [], **values)
