"""Expected discovery significance for a given signal strength (Asimov data), or the observed significance."""

import math

from .. import runner
from ._common import fit_options, freeze_args, need_ok, poi_args, resolve_model, result, split_args, study, workspace_for


@study
def significance(model, workdir, signal_strength=1.0, data="asimov", freeze="", set_parameters="", extra_args="", timeout=300):
    """Z of the background-only hypothesis: Asimov data with signal_strength signal (`significance_exp`), or the data in
    the card (`significance_obs`)."""
    info = resolve_model(model)
    ws = workspace_for(info, workdir, timeout=timeout)
    args = fit_options(info, accuracy=False) + poi_args(info)
    if data == "asimov":
        args += ["-t", "-1", "--expectSignal", repr(float(signal_strength))]
    elif data != "observed":
        raise ValueError(f"data must be asimov or observed, not {data!r}")
    if set_parameters:
        args += ["--setParameters", set_parameters]
    args += freeze_args(info, freeze) + split_args(extra_args)
    r = runner.run_combine(ws, "Significance", args, "significance", workdir, timeout)
    need_ok(r, "combine Significance")
    z = runner.parse_significance(r.root_file)
    from scipy.stats import norm
    key = "significance_exp" if data == "asimov" else "significance_obs"
    pkey = "pvalue_exp" if data == "asimov" else "pvalue_obs"
    meta = {key: z, pkey: float(norm.sf(z)), "signal_strength": signal_strength, "data": data, "poi": info.poi,
            "elapsed": r.elapsed}
    return result("success", f"{key} = {z:.4g} (p = {meta[pkey]:.3g}) for {info.poi} = {signal_strength:g}",
                  files=[r.root_file, r.log_path], **meta)
