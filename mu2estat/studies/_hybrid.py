"""Toy-based (frozen) CLs limits and p-values with Combine's HybridNew, as in mumep_ana's `selection_comparisons.py`
(`-M HybridNew --LHCmode LHC-limits -t -1 --rMin 0 --rMax .. --clsAcc 0.005 ...`).

Two modes of the limit:
  adaptive  one `combine -M HybridNew` call that throws toys at the points of its own search until the limit has converged
            (clsAcc/rAbsAcc/rRelAcc); `toys` is the batch size per iteration (0: Combine's default). Gives the limit on the
            data (`limit_obs`: the Asimov data, i.e. the median expected, with `data=asimov`) and its error.
  grid      a fixed grid of signal strengths, `toys` toys at each (`--singlePoint ... --saveHybridResult`, the points run
            `jobs` at a time with distinct seeds), merged with hadd and read back (`--readHybridResults --grid`) for the
            observed limit and the expected quantiles (`--expectedFromGrid`). The grid's CLs values are in `grid_points`.
`jobs` is the number of cores: the grid points run `jobs` at a time, the adaptive mode forks `jobs` processes.
"""

import math
import os
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import env, runner
from ._common import (StudyError, apply_extra, expect_args, fit_options, freeze_args, need_ok, poi_args, poi_sets, result, set_args,
                      split_args, workspace_for)

LHC_MODES = ("LHC-limits", "LHC-significance", "LHC-freq")
TEST_STATISTICS = ("", "LEP", "TEV", "LHC", "Profile")
# Settings of mumep_ana's legacy/cls_toys.sh
ACCURACY = {"clsAcc": 0.005, "confidenceTolerance": 0.05, "interpAcc": 0.1, "rRelAcc": 0.001, "rAbsAcc": 0.01}
MAX_TOYS = 1000000
EXPECTED_QUANTILES = (0.025, 0.16, 0.5, 0.84, 0.975)
QUANTILE_KEYS = {0.025: "exp_m2", 0.16: "exp_m1", 0.5: "exp_0", 0.84: "exp_p1", 0.975: "exp_p2"}


def _statistic_args(lhc_mode, test_statistic):
    if test_statistic:
        if test_statistic not in TEST_STATISTICS:
            raise StudyError(f"test_statistic must be one of {list(TEST_STATISTICS)}, not {test_statistic!r}")
        return ["--testStat", test_statistic]
    if lhc_mode not in LHC_MODES:
        raise StudyError(f"lhc_mode must be one of {list(LHC_MODES)}, not {lhc_mode!r}")
    return ["--LHCmode", lhc_mode]


def _fork(jobs):
    """Combine's own toy parallelism (0: no forking)."""
    return ["--fork", str(int(jobs) if int(jobs) > 1 else 0)]


def _accuracy(cls_acc=None):
    acc = dict(ACCURACY)
    if cls_acc is not None:
        acc["clsAcc"] = cls_acc
    out = []
    for k, v in acc.items():
        out += [f"--{k}", repr(float(v))]
    return out


def _check_counts(toys, jobs):
    if int(toys) < 0 or int(toys) > MAX_TOYS:
        raise StudyError(f"toys must be between 0 and {MAX_TOYS}")
    if int(jobs) < 1:
        raise StudyError("jobs must be >= 1")


def _data_args(info, data, expect_signal):
    if data == "asimov":
        return ["-t", "-1"] + expect_args(info, expect_signal)
    if data != "observed":
        raise StudyError(f"data must be asimov or observed (a blind HybridNew has no meaning), not {data!r}")
    return []


def _quantile_label(q):
    return QUANTILE_KEYS.get(round(q, 3), f"q{q:g}")


def hybrid_limit(info, ws, name, workdir, cl=0.90, data="asimov", expect_signal=0., r_min=0., r_max=None, toys=0, jobs=1,
                 seed=123456, mode="adaptive", n_points=8, points=(), lhc_mode="LHC-limits", test_statistic="",
                 cls_acc=None, freeze="", set_parameters="", extra_args="", timeout=1800):
    """HybridNew limit run(s) of a workspace. Returns (values dict, files, warnings, elapsed); raises StudyError."""
    _check_counts(toys, jobs)
    if mode not in ("adaptive", "grid"):
        raise StudyError(f"mode must be adaptive or grid, not {mode!r}")
    warnings, files = [], []
    stat = _statistic_args(lhc_mode, test_statistic)
    common = (stat + _data_args(info, data, expect_signal) + ["--cl", repr(float(cl))] + fit_options(info, accuracy=False)
              + set_args(poi_sets(info, expect_signal if data == "asimov" else None), set_parameters)
              + freeze_args(info, freeze) + (["--redefineSignalPOIs", info.poi] if len(info.pois) > 1 else []))
    r_lo = float(r_min)
    r_hi = float(r_max) if r_max is not None else None
    values = {"mode": mode}
    asym = {}
    if r_hi is None or (mode == "grid" and not len(points)):
        # size the search range (and the default grid) from the asymptotic limit (5x the median), capped by the model range
        from .limits import asymptotic_limits
        r, asym = asymptotic_limits(info, ws, name + "_asymptotic", workdir, cl, data, None, None, expect_signal, freeze,
                                    extra_args, set_parameters, timeout)
        files += [r.log_path] + ([r.root_file] if r.root_file else [])
        med = asym.get("limit_exp_0") or asym.get("limit_obs")
        hi = float(info.poi_range[1])
        if r.ok and med and med > 0:
            r_hi = r_hi if r_hi is not None else min(hi, 5. * med)
            values.update({f"asymptotic_{k}": v for k, v in asym.items()})
        else:
            asym = {}
            r_hi = r_hi if r_hi is not None else min(hi, 30.)
            warnings.append(f"no asymptotic limit to size the range ({r.error}); r_max = {r_hi:g}")
    if r_hi <= r_lo:
        raise StudyError(f"r_max ({r_hi:g}) must be above r_min ({r_lo:g})")
    values.update(r_min_used=r_lo, r_max_used=r_hi)
    rng = ["--rMin", repr(r_lo), "--rMax", repr(r_hi)]
    elapsed = 0.

    if mode == "adaptive":
        args = common + rng + _accuracy(cls_acc) + _fork(jobs) + ["-s", str(int(seed))] + (["-T", str(int(toys))] if toys else [])
        args = apply_extra(args, split_args(extra_args))
        r = runner.run_combine(ws, "HybridNew", args, name, workdir, timeout)
        need_ok(r, "combine HybridNew")
        h = runner.parse_hybridnew(r.root_file)
        values.update(limit_obs=h["limit"], limit_obs_err=h["limit_err"])
        files += [r.root_file, r.log_path]
        return values, files, warnings, r.elapsed

    # grid: toys at fixed signal strengths in parallel, merged, read back for the observed and expected limits
    if int(toys) <= 0:
        raise StudyError("the grid mode needs toys > 0 (toys per grid point)")
    if len(points):
        pts = [float(p) for p in points]
    elif asym.get("limit_exp_m2") and asym.get("limit_exp_p2"):
        # the grid spans the asymptotic -2 sigma to +2 sigma expected limits (widened), where the CLs crossings are
        pts = [float(x) for x in np.linspace(max(r_lo, 0.6 * asym["limit_exp_m2"]), min(r_hi, 1.3 * asym["limit_exp_p2"]), int(n_points))]
    else:
        pts = [float(x) for x in np.linspace(r_lo, r_hi, int(n_points) + 1)[1:]]
    if not pts or min(pts) < 0:
        raise StudyError("grid points must be non-negative signal strengths")
    pdir = os.path.join(workdir, f"{name}_grid")

    def one(item):
        i, pt = item
        a = common + ["--singlePoint", repr(pt), "--saveHybridResult", "-T", str(int(toys)), "--clsAcc", "0", "-s", str(int(seed) + i + 1),
                      "--fork", "0"] + rng
        a = apply_extra(a, split_args(extra_args))
        return runner.run_combine(ws, "HybridNew", a, f"{name}_pt{i}", pdir, timeout)

    with ThreadPoolExecutor(max_workers=int(jobs)) as pool:
        runs = list(pool.map(one, enumerate(pts)))
    good = [r for r in runs if r.ok]
    files += [r.log_path for r in runs]
    elapsed += sum(r.elapsed for r in runs)
    if not good:
        raise StudyError(f"no grid point succeeded: {runs[0].error}; see {runs[0].log_path}")
    if len(good) < len(runs):
        warnings.append(f"{len(runs) - len(good)}/{len(runs)} grid points failed")
    # points with CLs = 0 (or 1) +- 0 (far above/below the limit) carry no information and spoil Combine's fit of the
    # observed CLs curve: the observed limit is read from the grid without them, the expected bands from all points
    cls_values = []
    for r in good:
        try:
            cls_values.append(runner.parse_hybridnew(r.root_file))
        except Exception:
            cls_values.append({"limit": float("nan"), "limit_err": 0.})
    informative = [r for r, c in zip(good, cls_values) if c["limit_err"] > 0 and 0. < c["limit"] < 1.]
    if len(informative) < 2:
        warnings.append("fewer than 2 grid points with 0 < CLs < 1 and an error: the grid does not bracket the limit; "
                        "widen r_min/r_max or give `points`")
        informative = good
    elif len(informative) < len(good):
        warnings.append(f"{len(good) - len(informative)} grid point(s) with CLs = 0 or 1 (no error) left out of the observed limit")
    merged = os.path.join(pdir, "grid.root")
    merged_obs = os.path.join(pdir, "grid_observed.root")
    try:
        hadd = env.find_tool("hadd")
    except env.EnvironmentError_ as e:
        raise StudyError(str(e))
    for out, runs_ in ((merged, good), (merged_obs, informative)):
        cmd = env.wrap_command([hadd, "-f", out] + [r.root_file for r in runs_], cwd=pdir, extra_binds=[pdir])
        proc = subprocess.run(cmd, cwd=pdir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode != 0 or not os.path.isfile(out):
            raise StudyError(f"hadd of the grid points failed: {proc.stdout[-300:]}")
    read = (stat + ["--cl", repr(float(cl)), "--readHybridResults", "--rMin", repr(r_lo), "--rMax", repr(r_hi)]
            + set_args(poi_sets(info, None)) + freeze_args(info, freeze) + (["--redefineSignalPOIs", info.poi] if len(info.pois) > 1 else []))
    obs = runner.run_combine(ws, "HybridNew", read + [f"--grid={merged_obs}"], name + "_obs", pdir, timeout)
    need_ok(obs, "combine HybridNew --readHybridResults")
    values["limit_obs"] = runner.parse_hybridnew(obs.root_file)["limit"]
    values["limit_obs_err"] = runner.parse_hybridnew(obs.root_file)["limit_err"]
    files += [obs.root_file, obs.log_path]
    for q in EXPECTED_QUANTILES:
        rq = runner.run_combine(ws, "HybridNew", read + [f"--grid={merged}", "--expectedFromGrid", repr(q)], f"{name}_q{q:g}", pdir, timeout)
        if rq.ok:
            values[f"limit_{_quantile_label(q)}"] = runner.parse_hybridnew(rq.root_file)["limit"]
            files += [rq.root_file, rq.log_path]
        else:
            warnings.append(f"expected quantile {q:g}: {rq.error}")
    values.update(grid_toys=int(toys), grid_points=pts, grid_cls=[c["limit"] for c in cls_values],
                  grid_cls_err=[c["limit_err"] for c in cls_values], grid_merged=merged)
    return values, files + [merged], warnings, elapsed


def hybrid_significance(info, workdir, signal_strength, data, r_min, r_max, freeze, set_parameters, extra_args, timeout, toys, seed,
                        jobs, test_statistic):
    """The `significance` study with method=hybridnew: p-value and Z of the background-only hypothesis from toys."""
    _check_counts(toys, jobs)
    if data not in ("asimov", "observed"):
        raise ValueError(f"data must be asimov or observed, not {data!r}")
    s = float(signal_strength)
    ws = workspace_for(info, workdir, timeout=timeout)
    hi = float(r_max) if r_max is not None else min(float(info.poi_range[1]), 20. * s if data == "asimov" and s > 0 else 100.)
    args = (_statistic_args("LHC-significance", test_statistic) + ["--significance"] + _data_args(info, data, s)
            + fit_options(info, accuracy=False) + poi_args(info, r_min=r_min, r_max=hi) + ["-T", str(int(toys) or 500)]
            + _fork(jobs) + ["-s", str(int(seed))] + set_args(poi_sets(info, s if data == "asimov" else None), set_parameters)
            + freeze_args(info, freeze))
    args = apply_extra(args, split_args(extra_args))
    r = runner.run_combine(ws, "HybridNew", args, "significance_hybrid", workdir, timeout)
    need_ok(r, "combine HybridNew --significance")
    h = runner.parse_hybridnew(r.root_file)
    from scipy.stats import norm
    z, zerr = h["limit"], h["limit_err"]
    p = float(norm.sf(z))
    perr = float(norm.pdf(z) * zerr) if math.isfinite(zerr) else float("nan")
    key, pkey = ("significance_exp", "pvalue_exp") if data == "asimov" else ("significance_obs", "pvalue_obs")
    meta = {key: z, pkey: p, "significance_err": zerr, "pvalue_err": perr, "signal_strength": signal_strength, "data": data,
            "poi": info.poi, "method": "hybridnew", "toys": int(toys) or 500, "elapsed": r.elapsed}
    msg = f"{key} = {z:.4g} +- {zerr:.2g} (p = {p:.3g}, toys) for {info.poi} = {signal_strength:g}"
    return result("success", msg, files=[r.root_file, r.log_path], **meta)
