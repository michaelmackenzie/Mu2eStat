"""Expected limit with all nuisances profiled versus the same model with nuisances frozen (statistics only)."""

from ._common import need_ok, resolve_model, result, study, workspace_for
from .limits import asymptotic_limits


@study
def nuisance_comparison(model, workdir, freeze="allConstrainedNuisances", cl=0.90, r_min=None, r_max=None,
                        set_parameters="", extra_args="", timeout=300):
    """Asimov limits with everything profiled and with `freeze` held at its pre-fit values (default: every constrained
    nuisance, i.e. statistical uncertainty only). `freeze` may also be a nuisance group or a comma list."""
    info = resolve_model(model)
    ws = workspace_for(info, workdir, timeout=timeout)
    runs = {}
    for label, fr in (("full", ""), ("frozen", freeze)):
        r, values = asymptotic_limits(info, ws, f"nuis_{label}", workdir, cl, "asimov", r_min, r_max, 0., fr, extra_args,
                                      set_parameters, timeout, extra=["--noFitAsimov"])
        need_ok(r, f"combine ({label})")
        runs[label] = (r, values)
    full, frozen = runs["full"][1], runs["frozen"][1]
    meta = {f"{k}_{label}": v for label, (_, vals) in runs.items() for k, v in vals.items()}
    meta.update({"limit_exp_0": full["limit_exp_0"], "frozen": freeze, "cl": cl,
                 "systematic_degradation": full["limit_exp_0"] / frozen["limit_exp_0"] - 1.})
    msg = (f"expected limit {full['limit_exp_0']:.4g} (all profiled) vs {frozen['limit_exp_0']:.4g} (frozen: {freeze}); "
           f"nuisances cost {100*meta['systematic_degradation']:.1f}%")
    return result("success", msg, files=[runs[k][0].root_file for k in runs] + [runs[k][0].log_path for k in runs], **meta)
