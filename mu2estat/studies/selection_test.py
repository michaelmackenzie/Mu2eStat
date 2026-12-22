"""Selection test: an extra cut on an existing Mu2eEvtAna set, re-filled from the per-event trees, and the limit it gives.

The `model` of this task is a config-builder JSON config (not a model directory). The sample files of the config are
re-filled into `<workdir>/hists` with the cut applied to the tree of `in_set` (`mu2estat.refill`), the config is
rewritten to read the new set and its files, the model is built with the existing config builder, and the `limits` study
runs on it."""

import copy
import json
import os
import re
import shlex

from .. import runner
from ._common import StudyError, result, study
from .limits import limits as limits_study


def parse_refill(refill="", in_set="", out_set="", cut=""):
    """The list of {in_set, out_set, cut}: `refill` is a JSON list (or one object) of them, or the three single values."""
    specs = []
    if str(refill).strip():
        try:
            data = json.loads(refill) if isinstance(refill, str) else refill
        except json.JSONDecodeError as e:
            raise StudyError(f"refill is not valid JSON: {e}") from None
        specs = [data] if isinstance(data, dict) else list(data)
    if in_set or out_set or cut:
        specs.append(dict(in_set=in_set, out_set=out_set, cut=cut))
    if not specs:
        raise StudyError("no cut given: pass refill='[{\"in_set\": 75, \"out_set\": 175, \"cut\": \"trk_t0 > 700\"}]' "
                         "or in_set, out_set and cut")
    for s in specs:
        if not isinstance(s, dict) or any(not str(s.get(k, "")).strip() for k in ("in_set", "out_set", "cut")):
            raise StudyError(f"refill spec {s!r}: needs in_set, out_set and cut")
    return specs


def parse_overrides(text):
    """Config builder overrides from 'key=value key=value' (shell quoting) -> dict."""
    out = {}
    for tok in shlex.split(text or ""):
        if "=" not in tok:
            raise StudyError(f"override {tok!r} is not of the form key=value")
        k, v = tok.split("=", 1)
        out[k.strip()] = v
    return out


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def _variations(cfg):
    """Every variation dict of the config's processes."""
    for ch in cfg.get("channels", []):
        for p in ch.get("processes", []):
            yield from p.get("variations", [])


def _uses_variations(cfg, sets):
    """The in_sets whose sys_<set> histograms the config reads (variations by `set`/`sets` or by histogram name)."""
    found = set()
    for v in _variations(cfg):
        for s in ([v["set"]] if "set" in v else []) + list(v.get("sets", [])):
            if str(s) in sets:
                found.add(str(s))
        for key in ("hist", "up", "down"):
            m = re.match(r"sys_(\d+)/", str(v.get(key, "")))
            if m and m.group(1) in sets:
                found.add(m.group(1))
    return sorted(found)


def remap_config(cfg, specs, copy_variations=False):
    """Copy of `cfg` whose histogram references `<dir>_<in_set>/<name>` read `<dir>_<out_set>/<name>` (the sets that are
    re-filled); returns (new config, [referenced re-filled `trk_<out_set>/<name>` paths]). Variations on a re-filled set
    are followed only with copy_variations (the caller refuses them otherwise)."""
    new = copy.deepcopy(cfg)
    mapping = {s["in_set"]: s["out_set"] for s in specs}
    kinds = "trk|evt|crv|trs" + ("|sys" if copy_variations else "")
    pattern = re.compile(rf"(?<![A-Za-z0-9_])({kinds})_({'|'.join(map(re.escape, mapping))})/")

    def fix(x):
        if isinstance(x, str):
            return pattern.sub(lambda m: f"{m.group(1)}_{mapping[m.group(2)]}/", x)
        if isinstance(x, dict):
            out = {k: fix(v) for k, v in x.items()}
            if copy_variations and ("systematic" in out or "name" in out):
                if "set" in x and str(x["set"]) in mapping:
                    out["set"] = type(x["set"])(mapping[str(x["set"])]) if isinstance(x["set"], int) else mapping[str(x["set"])]
                if "sets" in x:
                    out["sets"] = [type(s)(mapping.get(str(s), s)) if isinstance(s, int) and str(s) in mapping else mapping.get(str(s), s)
                                   for s in x["sets"]]
            return out
        if isinstance(x, list):
            return [fix(v) for v in x]
        return x

    new = fix(new)
    refs = sorted({m for s in _strings(new) for m in re.findall(rf"trk_(?:{'|'.join(map(re.escape, mapping.values()))})/\w+", s)})
    return new, refs


def _sample_files(cfg, hist_dir):
    """{sample: [absolute file path]} of the enabled `files` samples; input-fed samples are not supported."""
    out = {}
    for s in cfg["samples"]:
        if not s.get("enabled", True):
            continue
        if "input" in s:
            raise StudyError(f"sample {s['name']} takes its files from the step inputs ('input'): give it 'files' for the "
                             "selection test")
        paths = []
        for p in ([s["files"]] if isinstance(s["files"], str) else s["files"]):
            p = os.path.expandvars(os.path.expanduser(p))
            if not os.path.isabs(p) and hist_dir:
                p = os.path.join(hist_dir, p)
            paths.append(os.path.abspath(p))
        out[s["name"]] = paths
    return out


LIMIT_KEYS = ("cl", "data", "r_min", "r_max", "expect_signal", "freeze", "set_parameters", "extra_args", "timeout",
              "mask_channels")
MAX_JOBS = 8                      # hard cap of the parallel model builds / limits of a check (AGENTS.md: 20 cores in total)


def _setup(model, workdir, specs, overrides="", copy_variations=False, keep="minimal", keep_sets="", trees=True):
    """Everything that is known before the refill: the remapped config, the files, the refill plan and the directories a
    minimal file keeps. Returns a JSON-serializable dict (`plan` is the argument of `refill.refill_multi`)."""
    from .. import config_builder, refill as rf

    ov = parse_overrides(overrides)
    try:
        cfg = config_builder.load_config(model)
    except config_builder.ConfigError as e:
        raise StudyError(str(e)) from None
    if any("file" in (ch.get("data") or {}) for ch in cfg.get("channels", [])):
        raise StudyError("channels with data from a file are not supported by selection_test")
    hist_dir = ov.pop("hist_dir", None)
    if hist_dir is None:
        hist_dir = cfg.get("hist_dir", "")
    hist_dir = os.path.expandvars(os.path.expanduser(hist_dir)) if hist_dir else ""
    ins = {str(s["in_set"]) for s in specs}
    used = _uses_variations(cfg, ins)
    if used and not copy_variations:
        raise StudyError(f"the config reads the sys_{', sys_'.join(used)} variation histograms, which cannot be re-filled "
                         "(the trees are nominal only). Drop the variations from the config, or pass copy_variations=true "
                         "to use the variations of the original selection for the cut selection (with a warning)")
    new_cfg, refs = remap_config(cfg, [dict(in_set=str(s["in_set"]), out_set=str(s["out_set"])) for s in specs], copy_variations)
    if keep not in rf.KEEP_MODES:
        raise StudyError(f"keep must be one of {rf.KEEP_MODES}, got {keep!r}")

    sample_files = _sample_files(cfg, hist_dir)
    files = list(dict.fromkeys(f for fs in sample_files.values() for f in fs))
    hists = os.path.join(workdir, "hists")
    base = hist_dir if hist_dir and all(not os.path.relpath(f, hist_dir).startswith("..") for f in files) else None
    try:
        outputs = rf.output_paths(files, hists, base)
    except rf.RefillError as e:
        raise StudyError(str(e)) from None
    plan = dict(outdir=hists, specs=specs, copy_variations=copy_variations, keep=keep, trees=trees)
    if keep == "minimal":
        try:
            dirs = config_builder.config_hist_dirs(new_cfg, ov)
        except config_builder.ConfigError as e:
            raise StudyError(f"which histogram directories the config reads: {e}") from None
        extra = [x.strip() for x in str(keep_sets or "").replace(";", ",").split(",") if x.strip()]
        per_file = {f: set(extra) for f in files}
        for name, fs in sample_files.items():
            for f in fs:
                per_file[f] |= set(dirs.get(name, []))
        plan["keep_sets"] = {f: sorted(d) for f, d in per_file.items()}
    return dict(workdir=workdir, specs=specs, ov=ov, new_cfg=new_cfg, refs=refs, used=used, copy_variations=copy_variations,
                sample_files=sample_files, outputs=outputs, hists=hists, base=base, plan=plan, files=files)


def _clean_outputs(ctx):
    for o in ctx["outputs"].values():
        if os.path.exists(o):
            os.remove(o)                                  # this work directory's own earlier result


def _finish_impl(model, workdir, ctx=None, reports=None, limit=None):
    """Remapped config -> model -> limits for a refilled work directory (`ctx` from `_setup`, `reports` of the refill)."""
    from .. import config_builder

    specs, new_cfg, refs, used = ctx["specs"], ctx["new_cfg"], ctx["refs"], ctx["used"]
    sample_files, outputs, hists, ov = ctx["sample_files"], ctx["outputs"], ctx["hists"], ctx["ov"]
    by_file = {r["source"]: r for r in reports}

    # the histograms the config reads from the new sets must have been re-filled
    done = set.intersection(*(set(s["refilled"]) for r in reports for s in r["sets"])) if reports else set()
    missing = sorted(r for r in refs if r.split("/", 1)[1] not in done)
    if missing:
        raise StudyError(f"the config reads {missing}, which cannot be re-filled from the tree (no tree branch); "
                         "see docs/selection_test.md for the re-fillable histograms")

    new_cfg = dict(new_cfg)
    new_cfg["samples"] = [dict(s) for s in new_cfg["samples"]]
    for s in new_cfg["samples"]:
        if s["name"] in sample_files:
            s["files"] = [os.path.relpath(outputs[f], hists) for f in sample_files[s["name"]]]
    new_cfg["hist_dir"] = hists
    cfg_path = os.path.join(workdir, "config_refilled.json")
    runner.write_json(cfg_path, new_cfg)
    model_dir = os.path.join(workdir, "model")
    try:
        config_builder.build(model_dir, config=new_cfg, **{k: v for k, v in ov.items()})
    except config_builder.ConfigError as e:
        raise StudyError(f"building the model of the re-filled config: {e}") from None
    with open(os.path.join(model_dir, "config_builder.json")) as f:
        info = json.load(f)

    meta, warnings = {}, []
    for r in reports:
        for s in r["sets"]:
            warnings += [f"{os.path.basename(r['source'])}: {w}" for w in s["warnings"]]
    for name, fs in sample_files.items():
        weights = {w["file"]: w["weight"] for w in info["samples"].get(name, {}).get("weights", [])}
        for sp in specs:
            o = str(sp["out_set"])
            tot = {"entries_in": 0, "entries_out": 0, "sumw_in": 0., "sumw_out": 0., "n_in": 0., "n_out": 0.}
            for f in fs:
                rep = next(x for x in by_file[f]["sets"] if x["out_set"] == o)
                for k in ("entries_in", "entries_out", "sumw_in", "sumw_out"):
                    tot[k] += rep[k]
                w = weights.get(outputs[f])
                if w is not None:
                    tot["n_in"] += rep["sumw_in"] * w
                    tot["n_out"] += rep["sumw_out"] * w
            for k, v in tot.items():
                meta[f"{k}_{name}_{o}"] = v
            meta[f"eff_{name}_{o}"] = tot["sumw_out"] / tot["sumw_in"] if tot["sumw_in"] else 0.
    for ch, c in info["channels"].items():
        for proc, y in c["yields"].items():
            meta[f"yield_{ch}_{proc}"] = y
    for key in ("dropped_processes", "narrowed_fit_ranges"):      # empty processes (config_builder empty_process=drop)
        if info.get(key):
            meta[key] = info[key]
            warnings += [f"{key}: channel {d['channel']} process {d['process']}: {d['reason']}" for d in info[key]]
    lim = dict(limit or {})
    res = limits_study(model_dir, os.path.join(workdir, "limits"), **lim)
    if res["status"] != "success":
        raise StudyError(f"limits on the re-filled model failed: {res['message']}")
    meta.update({k: v for k, v in res["metadata"].items() if k.startswith("limit_")})
    msg = res["message"] + "; cut: " + "; ".join(f"set {s['in_set']}->{s['out_set']}: {s['cut']}" for s in specs)
    if ctx["copy_variations"] and used:
        warnings.append("variation histograms are copies of the original selection's (not re-filled)")
    return result("success", msg, files=[cfg_path, os.path.join(model_dir, "combined.txt")] + res["files"],
                  specs=specs, model_dir=model_dir, hist_dir=hists, refill_reports=reports, warnings=warnings,
                  cl=lim.get("cl"), data=lim.get("data"), **meta)


_finish_impl.__name__ = "selection_test"          # the task name in the result metadata
_finish = study(_finish_impl)


def _limit_kwargs(cl, data, r_min, r_max, expect_signal, freeze, set_parameters, extra_args, timeout, mask_channels):
    return dict(cl=cl, data=data, r_min=r_min, r_max=r_max, expect_signal=expect_signal, freeze=freeze,
                set_parameters=set_parameters, extra_args=extra_args, timeout=timeout, mask_channels=mask_channels)


@study
def selection_test(model, workdir, refill="", in_set="", out_set="", cut="", overrides="", copy_variations=False,
                   overwrite=False, keep="minimal", keep_sets="", mask_channels="", cl=0.90, data="asimov", r_min=None,
                   r_max=None, expect_signal=0., freeze="", set_parameters="", extra_args="", timeout=300):
    """Expected limit with an extra cut on an existing selection set, without re-running Mu2eEvtAna.

    `model` is a config-builder JSON config. Its sample files are re-filled into <workdir>/hists (mu2estat.refill): the
    trk_<out_set> histograms from the trs_<in_set> tree entries that pass `cut` (a C++ expression of the tree branch
    names, e.g. 'trk_t0 > 700 && trk_qual > 0.2'), the Norm tree untouched. The config is then built with its histograms
    of in_set read from out_set, and the `limits` study runs on the model. Several sets (e.g. a signal set and the CRV-tagged
    set a cosmic estimate uses) are given with `refill`, a JSON list of {in_set, out_set, cut}. `overrides` are config
    builder overrides ('key=value key=value'). Variations (sys_<set>) cannot be re-filled: a config that reads them for a
    re-filled set is refused unless copy_variations is set (they are then those of the original selection).
    `keep` selects what the re-filled files hold: "minimal" (default) only the Norm tree and other Ana/data, the Ana/sets
    and Ana/selection_config records, the new sets and the histogram directories the config reads (plus `keep_sets`, extra
    directory names or set ids, comma separated); "all" a full copy of every input file with the new sets added."""
    from .. import refill as rf

    specs = parse_refill(refill, in_set, out_set, cut)
    ctx = _setup(model, workdir, specs, overrides, copy_variations, keep, keep_sets)
    try:
        _clean_outputs(ctx)
        reports = rf.refill_multi(ctx["files"], [ctx["plan"]], base_dir=ctx["base"], overwrite=overwrite)[0]
    except rf.RefillError as e:
        raise StudyError(str(e)) from None
    res = _finish(model, workdir, ctx=ctx, reports=reports,
                  limit=_limit_kwargs(cl, data, r_min, r_max, expect_signal, freeze, set_parameters, extra_args, timeout,
                                      mask_channels))
    if res["status"] != "success":
        raise StudyError(res["message"])
    return res


def check_candidates(model, candidates, in_set, out_set, overrides="", jobs=2, keep="minimal", keep_sets="", overwrite=False,
                     mask_channels="", cl=0.90, data="asimov", r_min=None, r_max=None, expect_signal=0., freeze="",
                     set_parameters="", extra_args="", timeout=300, trees=False):
    """`selection_test` of several cuts of the same set in one pass: `candidates` is a list of {workdir, cut}. The sample
    files are refilled for all candidates together (one event loop per input file: the cuts are columns of one RDataFrame,
    each candidate gets its own files in <workdir>/hists; the cuts are evaluated over the whole tree but only the entries that
    pass at least one of them are read further; `trees=False` (default here: only the histograms feed the model) writes no
    selected `trs_<out_set>` tree, which costs about as much as the refill itself; the statistics are always those of the
    full input trees), then the models are built and the limits run for up to `jobs`
    candidates at a time (each in its own process, one thread each; `jobs` is capped at MAX_JOBS). Returns one result
    dict per candidate, the same as `selection_test` returns for that candidate alone (written to its result.json)."""
    from .. import refill as rf

    jobs = max(1, min(int(jobs), MAX_JOBS))
    lim = _limit_kwargs(cl, data, r_min, r_max, expect_signal, freeze, set_parameters, extra_args, timeout, mask_channels)
    results = [None] * len(candidates)
    ctxs = {}
    for k, c in enumerate(candidates):
        wd = os.path.abspath(c["workdir"])
        os.makedirs(wd, exist_ok=True)
        try:
            ctxs[k] = _setup(model, wd, [dict(in_set=str(in_set), out_set=str(out_set), cut=c["cut"])], overrides, False, keep,
                             keep_sets, trees)
            _clean_outputs(ctxs[k])
        except StudyError as e:
            results[k] = _write_result(wd, result("error", str(e)))
    if ctxs:
        ks = sorted(ctxs)
        base = ctxs[ks[0]]["base"]
        files = ctxs[ks[0]]["files"]
        try:
            reps = rf.refill_multi(files, [ctxs[k]["plan"] for k in ks], base_dir=base, overwrite=overwrite)
            todo = list(zip(ks, reps))
        except rf.RefillError as e:
            # one bad candidate must not stop the others: nothing was written, so refill them one by one
            todo = []
            for k in ks:
                try:
                    todo.append((k, rf.refill_multi(files, [ctxs[k]["plan"]], base_dir=base, overwrite=overwrite)[0]))
                except rf.RefillError as e1:
                    results[k] = _write_result(ctxs[k]["workdir"], result("error", str(e1)))
        ks = todo
        _run_finish(model, ctxs, ks, lim, jobs, results)
    return results


def _write_result(workdir, res):
    res["metadata"].setdefault("task", "selection_test")
    path = os.path.join(workdir, "result.json")
    runner.write_json(path, res)
    res["files"].append(path)
    return res


def _run_finish(model, ctxs, todo, lim, jobs, results):
    """`_finish` for the (candidate, reports) pairs of `todo`: in this process for jobs == 1, else in `jobs` worker processes."""
    if jobs <= 1 or len(todo) <= 1:
        for k, reports in todo:
            results[k] = _finish(model, ctxs[k]["workdir"], ctx=ctxs[k], reports=reports, limit=lim)
        return
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor

    env = dict(os.environ, **runner.SINGLE_THREAD_ENV)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env["PYTHONPATH"] = os.pathsep.join([root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))

    def one(item):
        k, reports = item
        wd = ctxs[k]["workdir"]
        args = os.path.join(wd, "finish_args.json")
        runner.write_json(args, dict(model=model, workdir=wd, ctx=ctxs[k], reports=reports, limit=lim))
        out = os.path.join(wd, "result.json")
        if os.path.exists(out):
            os.remove(out)
        with open(os.path.join(wd, "finish.log"), "w") as log:
            proc = subprocess.run([sys.executable, "-m", "mu2estat.studies._check_worker", args], env=env, stdout=log,
                                  stderr=subprocess.STDOUT, cwd=wd)
        if os.path.isfile(out):
            with open(out) as f:
                return k, json.load(f)
        return k, result("error", f"the check worker exited with status {proc.returncode} without a result (see {wd}/finish.log)")

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for k, res in pool.map(one, todo):
            results[k] = res
