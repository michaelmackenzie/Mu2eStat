"""Cut-and-count limits and significance: counting models (one bin per channel) from yields and their uncertainties.

A port of the cut-and-count part of mumep_ana's `selection_comparisons.py`: for a counting card the Asimov CLs limit with all
uncertainties and with statistics only (constrained nuisances frozen), the Asimov significance, optionally the toy-based
(HybridNew) limit, and the comparison with the shape model it was derived from (the `cc/` directory that
`mu2estat.config_builder` and mu2ecombine's `counting_model` write next to a shape model).

The counting model is either read from disk (`model` is the shape model directory with a `cc/` subdirectory, a counting model
directory or a counting card) or written from yields given in the `yields` JSON (`model` is then ignored):

    {"signal": 0.32,                       events at signal strength 1
     "signal_unc": 0.10,                   relative log-normal uncertainty of the signal (optional)
     "backgrounds": {"dio": 0.05, "cosmic": {"rate": 5.0, "unc": 0.2}},     events (and relative uncertainty) each
     "observed": 5.1}                      observed events (default: the background sum; needed for data=observed)
"""

import json
import math
import os
import re
import shlex
from concurrent.futures import ThreadPoolExecutor

from . import _plots
from ._common import StudyError, _option_groups, resolve_model, result, split_args, study
from .hybrid_limits import hybrid_limits
from .limits import limits
from .significance import significance

STAT_ONLY = "allConstrainedNuisances"
LIMIT_ONLY_OPTIONS = ("--rAbsAcc", "--rRelAcc", "--noFitAsimov")   # accepted by AsymptoticLimits only: dropped for the significance
HEADER_KEYS = ("R_mue used for signal", "N(POT)", "Livetime", "N(muons)")


def _name(text):
    return re.sub(r"[^A-Za-z0-9_]", "_", str(text))


def write_yields_card(yields, outdir):
    """Write a one-bin counting card (combined.txt in outdir) from the `yields` dict/JSON. Returns the directory."""
    spec = json.loads(yields) if isinstance(yields, str) else dict(yields)
    try:
        sig = float(spec["signal"])
        bkgs = spec["backgrounds"]
    except (KeyError, TypeError, ValueError) as e:
        raise StudyError(f"yields needs 'signal' (events at signal strength 1) and 'backgrounds': {e}") from e
    if sig <= 0:
        raise StudyError("the signal yield must be positive")
    procs = [("signal", sig, float(spec.get("signal_unc", 0.) or 0.))]
    for n, v in (bkgs.items() if isinstance(bkgs, dict) else enumerate(bkgs)):
        rate, unc = (float(v["rate"]), float(v.get("unc", 0.) or 0.)) if isinstance(v, dict) else (float(v), 0.)
        if rate < 0:
            raise StudyError(f"background {n}: negative yield")
        procs.append((_name(n), rate, unc))
    names = [p[0] for p in procs]
    if len(set(names)) != len(names) or "signal" in names[1:]:
        raise StudyError("background names must be distinct and not 'signal'")
    if any(p[2] < 0 for p in procs):
        raise StudyError("uncertainties are relative and must be non-negative")
    total_b = sum(p[1] for p in procs[1:])
    obs = spec.get("observed")
    obs = float(obs) if obs is not None else total_b
    cols = len(procs)
    lines = ["# Counting model written by mu2estat cut_and_count from yields", "imax 1", f"jmax {cols - 1}", "kmax *", "-" * 60,
             "bin sr", f"observation {obs:g}", "-" * 60,
             "bin " + " ".join("sr" for _ in procs), "process " + " ".join(names), "process " + " ".join(str(i) for i in range(cols)),
             "rate " + " ".join(f"{p[1]:.10g}" for p in procs), "-" * 60]
    for i, (n, _, unc) in enumerate(procs):
        if unc > 0:
            lines.append(f"unc_{n} lnN " + " ".join(f"{1. + unc:.6g}" if j == i else "-" for j in range(cols)))
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "combined.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return outdir, {"observed": obs, "signal": sig, "background": total_b}


def _is_counting(card):
    with open(card) as f:
        return not any(l.split()[:1] == ["shapes"] for l in f)


def _header(card):
    out = {}
    try:
        with open(card) as f:
            for line in f:
                if not line.startswith("#"):
                    break
                m = re.match(r"#\s*(Window|Signal efficiency)\s*\(([^)]*)\):\s*(.*)", line)
                if m:
                    out[f"{m.group(1).lower().replace(' ', '_')}_{m.group(2)}"] = m.group(3).strip()
                for k in HEADER_KEYS:
                    if line.startswith(f"# {k}:"):
                        try:
                            out[_name(k).lower()] = float(line.split(":")[1])
                        except ValueError:
                            pass
    except OSError:
        pass
    return out


@study
def cut_and_count(model, workdir, cl=0.90, data="asimov", expect_signal=0., signal_strength=1.0, r_min=None, r_max=None,
                  stat_only=True, significance_too=True, compare_shape=False, toys=0, hybrid_mode="adaptive", cls_acc=0.005, seed=123456, jobs=1,
                  yields="", cc_dir="cc", freeze="", set_parameters="", extra_args="", timeout=300, poi="", other_pois="fix"):
    """Cut-and-count limits (and significance) of a counting model. See the module documentation for the inputs.

    Metadata: the Asimov (or observed) CLs limits `limit_*` with all uncertainties, `limit_exp_0_stat_only`, the Asimov
    significance at `signal_strength` (`significance_exp`, `significance_exp_stat_only`), `systematic_degradation` (the
    ratio of the limits), and with `compare_shape` the limits of the shape model (`limit_exp_0_shape[_stat_only]`,
    `cc_to_shape_ratio`) as in mumep_ana's comparison table. With `toys` > 0 the toy-based CLs limit of the counting model
    (`limit_hybrid`, `limit_hybrid_err`; `hybrid_mode`, `jobs` cores; see `hybrid_limits`). `reference_br` is the branching
    fraction one unit of r stands for, from the card header when it has one, and `br_exp_0` the limit in those units."""
    counting_dir, shape_dir, info_in = None, None, {}
    if str(yields).strip():
        counting_dir, info_in = write_yields_card(yields, os.path.join(workdir, "counting"))
        if r_max is None:
            r_max = 20. * (1. + math.sqrt(max(info_in["background"], 0.))) / info_in["signal"]
        spec = json.loads(yields) if isinstance(yields, str) else yields
        if data == "observed" and spec.get("observed") is None:
            raise StudyError("data=observed needs 'observed' in the yields")
    else:
        base = resolve_model(model)
        cc_card = os.path.join(base.directory, cc_dir, "combined.txt")
        if os.path.isfile(cc_card):
            counting_dir, shape_dir = os.path.dirname(cc_card), base.directory
        elif _is_counting(base.card):
            counting_dir = base.directory if base.card.endswith("combined.txt") else base.card
        else:
            raise StudyError(f"{base.card} is a shape model without a {cc_dir}/ counting model: write one (mu2ecombine "
                             "counting_model, the config builder's `counting` block) or give `yields`")
    if compare_shape and not shape_dir:
        raise StudyError("compare_shape needs a shape model directory with a counting model next to it")
    cinfo = resolve_model(counting_dir, poi, other_pois)
    common = dict(set_parameters=set_parameters, extra_args=extra_args, timeout=timeout, poi=poi, other_pois=other_pois)
    lim = dict(cl=cl, data=data, r_min=r_min, r_max=r_max, expect_signal=expect_signal, **common)
    sig_common = dict(common, extra_args=shlex.join(t for g in _option_groups(split_args(extra_args)) if g[0] not in LIMIT_ONLY_OPTIONS
                                                    for t in g[1:]))
    sig = dict(signal_strength=signal_strength, data="asimov" if data != "observed" else "observed", r_min=r_min, r_max=r_max, **sig_common)
    jobs_ = []   # (key, function, model dir, kwargs)
    freeze_all = ",".join(x for x in (freeze, STAT_ONLY) if x)
    jobs_.append(("limit", limits, counting_dir, dict(lim, freeze=freeze)))
    if stat_only:
        jobs_.append(("limit_stat_only", limits, counting_dir, dict(lim, freeze=freeze_all)))
    if significance_too:
        jobs_.append(("sig", significance, counting_dir, dict(sig, freeze=freeze)))
        if stat_only:
            jobs_.append(("sig_stat_only", significance, counting_dir, dict(sig, freeze=freeze_all)))
    if compare_shape:
        jobs_.append(("shape", limits, shape_dir, dict(lim, freeze=freeze)))
        if stat_only:
            jobs_.append(("shape_stat_only", limits, shape_dir, dict(lim, freeze=freeze_all)))

    def run(job):
        key, fn, mdir, kw = job
        return key, fn(mdir, os.path.join(workdir, key), **kw)

    with ThreadPoolExecutor(max_workers=int(jobs)) as pool:
        outcomes = dict(pool.map(run, jobs_))
    for key in ("limit",):
        if outcomes[key]["status"] != "success":
            raise StudyError(f"counting-model limit failed: {outcomes[key]['message']}")
    errors = [f"{k}: {o['message']}" for k, o in outcomes.items() if o["status"] != "success"]
    files = [f for o in outcomes.values() for f in o["files"] if not f.endswith("result.json")]
    warnings = [w for o in outcomes.values() for w in o["metadata"].get("warnings", [])]
    meta = {k: v for k, v in outcomes["limit"]["metadata"].items() if k.startswith("limit_")}
    meta.update(poi=cinfo.poi, counting_card=cinfo.card, shape_model=shape_dir, cl=cl, data=data, errors=errors, warnings=warnings,
                header=_header(cinfo.card))

    def take(key, name, dest):
        o = outcomes.get(key)
        if o and o["status"] == "success" and name in o["metadata"]:
            meta[dest] = o["metadata"][name]
    take("limit_stat_only", "limit_exp_0", "limit_exp_0_stat_only")
    take("limit_stat_only", "limit_obs", "limit_obs_stat_only")
    take("sig", "significance_exp" if data != "observed" else "significance_obs", "significance_exp" if data != "observed" else "significance_obs")
    take("sig_stat_only", "significance_exp" if data != "observed" else "significance_obs",
         "significance_exp_stat_only" if data != "observed" else "significance_obs_stat_only")
    take("shape", "limit_exp_0", "limit_exp_0_shape")
    take("shape_stat_only", "limit_exp_0", "limit_exp_0_shape_stat_only")
    take("shape", "limit_obs", "limit_obs_shape")
    if meta.get("limit_exp_0_stat_only"):
        meta["systematic_degradation"] = meta["limit_exp_0"] / meta["limit_exp_0_stat_only"] - 1.
    if meta.get("limit_exp_0_shape"):
        meta["cc_to_shape_ratio"] = meta["limit_exp_0"] / meta["limit_exp_0_shape"]
    unit = meta["header"].get("r_mue_used_for_signal")
    if unit:
        meta["reference_br"] = unit
        meta["br_exp_0"] = meta["limit_exp_0"] * unit
    if int(toys) > 0:
        h = hybrid_limits(counting_dir, os.path.join(workdir, "hybrid"), cl=cl, data=data if data != "blind" else "asimov",
                          expect_signal=expect_signal, toys=int(toys), mode=hybrid_mode, cls_acc=cls_acc, seed=seed, jobs=int(jobs), freeze=freeze,
                          set_parameters=set_parameters, extra_args=extra_args, timeout=max(timeout, 1800), poi=poi, other_pois=other_pois,
                          r_max=r_max)
        if h["status"] == "success":
            m = h["metadata"]
            meta.update(limit_hybrid=m["limit_obs"], limit_hybrid_err=m["limit_obs_err"], hybrid_mode=hybrid_mode)
            meta.update({f"hybrid_{k}": v for k, v in m.items() if k.startswith("limit_exp")})
            files += [f for f in h["files"] if not f.endswith("result.json")]
        else:
            errors.append(f"hybrid: {h['message']}")
    rows = [("counting, all uncertainties", "limit_exp_0"), ("counting, statistics only", "limit_exp_0_stat_only"),
            ("shape, all uncertainties", "limit_exp_0_shape"), ("shape, statistics only", "limit_exp_0_shape_stat_only"),
            ("counting, toys (HybridNew)", "limit_hybrid")]
    table = [(lab, meta[k]) for lab, k in rows if k in meta]
    if table:   # the summary figure: expected limits of each variant (the comparison table of selection_comparisons.py)
        fig, ax = _plots.new_axes()
        fig.subplots_adjust(left=0.36)
        ys = list(range(len(table)))[::-1]
        ax.barh(ys, [v for _, v in table], color=_plots.COLORS[0])
        ax.set_yticks(ys)
        ax.set_yticklabels([lab for lab, _ in table])
        ax.set_xlabel(f"Expected {int(round(100*cl))}% CL upper limit on {cinfo.poi}")
        files.append(_plots.save(fig, workdir, "cut_and_count"))
    msg = f"counting model: expected {int(round(100*cl))}% CL limit {meta['limit_exp_0']:.4g}"
    for k, lab in (("limit_exp_0_stat_only", "stat. only"), ("limit_exp_0_shape", "shape model"), ("limit_hybrid", "toys")):
        if k in meta:
            msg += f", {lab} {meta[k]:.4g}"
    if "significance_exp" in meta:
        msg += f"; expected Z = {meta['significance_exp']:.3g} at {cinfo.poi} = {signal_strength:g}"
    return result("success", msg + (f" ({len(errors)} sub-run(s) failed)" if errors else ""), files=files, **meta)
