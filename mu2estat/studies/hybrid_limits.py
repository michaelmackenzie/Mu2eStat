"""Toy-based CLs upper limits (Combine HybridNew): the frequentist cross-check of the asymptotic limits."""

import os

from ._common import number_list, resolve_model, result, study, workspace_for
from ._hybrid import hybrid_limit


@study
def hybrid_limits(model, workdir, cl=0.90, data="asimov", expect_signal=0., r_min=0., r_max=None, toys=0, mode="adaptive",
                  n_points=8, points="", seed=123456, jobs=1, lhc_mode="LHC-limits", test_statistic="", cls_acc=0.005,
                  freeze="", set_parameters="", extra_args="", timeout=1800, poi="", other_pois="fix"):
    """CLs upper limit from toys (Combine HybridNew, settings of mumep_ana's cls_toys.sh).

    mode `adaptive`: one search for the limit (`toys` = toys per iteration, 0: Combine's default), reported as `limit_obs`
    with `limit_obs_err` (the limit on the Asimov data, i.e. the median expected, for data=asimov). Mode `grid`: `toys`
    toys at each of `n_points` signal strengths (or the comma list `points`) in [r_min, r_max], merged and read back for the
    observed limit and the expected bands `limit_exp_*`. Without r_max the range is 5 x the asymptotic median limit
    (also reported as `asymptotic_limit_*`). `jobs` cores are used (forked toys / grid points in parallel)."""
    info = resolve_model(model, poi, other_pois)
    ws = workspace_for(info, workdir, timeout=timeout)
    values, files, warnings, elapsed = hybrid_limit(
        info, ws, "hybrid_limits", workdir, cl, data, expect_signal, r_min, r_max, toys, jobs, seed, mode, n_points,
        number_list(points), lhc_mode, test_statistic, cls_acc, freeze, set_parameters, extra_args, timeout)
    msg = f"{int(round(100*cl))}% CL toy limit on {info.poi} ({mode}): {values['limit_obs']:.4g} +- {values['limit_obs_err']:.2g}"
    if "asymptotic_limit_exp_0" in values:
        msg += f" (asymptotic median {values['asymptotic_limit_exp_0']:.4g})"
    return result("success", msg, files=files, cl=cl, data=data, poi=info.poi, other_pois=info.other_pois, toys=int(toys),
                  elapsed=elapsed, warnings=warnings, **values)
