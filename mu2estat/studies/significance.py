"""Expected discovery significance for a given signal strength (Asimov data), or the observed significance."""

import math

from .. import runner
from ._common import (apply_extra, expect_args, fit_options, freeze_args, need_ok, poi_args, poi_sets, resolve_model, result, set_args,
                      split_args, study, workspace_for)


@study
def significance(model, workdir, signal_strength=1.0, data="asimov", r_min=None, r_max=None, freeze="", set_parameters="",
                 extra_args="", timeout=300, poi="", other_pois="fix", method="asymptotic", toys=1000, seed=123456, jobs=1,
                 test_statistic=""):
    """Z of the background-only hypothesis: Asimov data with signal_strength signal (`significance_exp`), or the data in
    the card (`significance_obs`).

    The minimizer can miss the best fit when the POI range is much wider than the signal (a model range of [0, 1000]
    with an O(1) signal gives Z = 0 in Combine 11.1), so without an explicit r_max the upper bound is sized to the
    signal (20 x signal_strength for Asimov data, capped by the model range) and a zero result is retried with
    narrower ranges. `r_max_used` and `range_retries` report what was used.

    method `hybridnew`: the p-value from toys (Combine HybridNew, LHC-significance test statistic; `toys` background-only toys,
    `jobs` forked processes, `test_statistic` replaces the default if given), for the same Asimov/observed data; the result
    carries `pvalue_err` from the toy statistics. Models with several POIs: `poi` selects the one tested (the others
    set to 0 and frozen, or profiled with other_pois=float)."""
    info = resolve_model(model, poi, other_pois)
    if method == "hybridnew":
        from ._hybrid import hybrid_significance
        return hybrid_significance(info, workdir, signal_strength, data, r_min, r_max, freeze, set_parameters, extra_args, timeout,
                                   toys, seed, jobs, test_statistic)
    if method != "asymptotic":
        raise ValueError(f"method must be asymptotic or hybridnew, not {method!r}")
    ws = workspace_for(info, workdir, timeout=timeout)
    if data not in ("asimov", "observed"):
        raise ValueError(f"data must be asimov or observed, not {data!r}")
    s = float(signal_strength)
    model_hi = float(info.poi_range[1])
    if r_max is not None:
        candidates = [float(r_max)]
    elif data == "asimov" and s > 0:
        candidates = [min(model_hi, 20. * s), min(model_hi, 5. * s)]
    else:
        candidates = [model_hi, min(model_hi, 100.), min(model_hi, 20.)]
    candidates = [c for i, c in enumerate(candidates) if c > 0 and c not in candidates[:i]]
    z, r, used, tries = 0., None, None, 0
    for hi in candidates:
        args = fit_options(info, accuracy=False) + poi_args(info, r_min=r_min, r_max=hi)
        if data == "asimov":
            args += ["-t", "-1"] + expect_args(info, s)
        args += set_args(poi_sets(info, s if data == "asimov" else None), set_parameters)
        args = apply_extra(args + freeze_args(info, freeze), split_args(extra_args))
        name = "significance" if tries == 0 else f"significance_r{tries}"
        r = runner.run_combine(ws, "Significance", args, name, workdir, timeout)
        need_ok(r, "combine Significance")
        z, used, tries = runner.parse_significance(r.root_file), hi, tries + 1
        if z > 0 or (data == "asimov" and s <= 0):
            break
    from scipy.stats import norm
    key = "significance_exp" if data == "asimov" else "significance_obs"
    pkey = "pvalue_exp" if data == "asimov" else "pvalue_obs"
    meta = {key: z, pkey: float(norm.sf(z)), "signal_strength": signal_strength, "data": data, "poi": info.poi, "method": "asymptotic",
            "r_max_used": used, "range_retries": tries - 1, "elapsed": r.elapsed}
    msg = f"{key} = {z:.4g} (p = {meta[pkey]:.3g}) for {info.poi} = {signal_strength:g}, {info.poi} range up to {used:g}"
    if z == 0 and data == "asimov" and s > 0:
        msg += "; WARNING: zero significance with injected signal persisted after range retries, check the fit log"
    return result("success", msg, files=[r.root_file, r.log_path], **meta)
