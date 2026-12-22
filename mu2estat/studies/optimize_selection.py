"""Cut optimization on the per-event trees of the sample files of a config (task `optimize_selection`).

The `model` of this task is a config-builder JSON config (as for `selection_test`): its sample files, normalization and
signal flags define the signal and the backgrounds, the trees `trs_<set>/tree` the events. See `mu2estat.optimize` for the
method and docs/optimize.md for the variable declarations and outputs."""

import json
import os
import re

from .. import runner
from ._common import StudyError, result, study
from .selection_test import check_candidates


def _list(text, what, n=None):
    """A list of numbers from JSON ('[1, 2]') or a comma list ('1,2')."""
    if text is None or (isinstance(text, str) and not text.strip()):
        return None
    try:
        val = json.loads(text) if isinstance(text, str) else text
    except json.JSONDecodeError:
        try:
            val = [float(x) for x in str(text).replace(";", ",").split(",") if x.strip()]
        except ValueError:
            raise StudyError(f"{what}: cannot read {text!r} as a list of numbers") from None
    if not isinstance(val, (list, tuple)):
        raise StudyError(f"{what}: expected a list, got {text!r}")
    if n is not None and len(val) != n:
        raise StudyError(f"{what}: expected {n} numbers, got {len(val)}")
    return val


def _presel(text):
    """The preselection option: 'legacy', 'none', or a JSON list (parsed by mu2estat.optimize)."""
    return text if text is not None and str(text).strip() else "legacy"


def _max_entries(text):
    if text is None or str(text).strip() == "":
        return None
    try:
        return json.loads(str(text).strip())
    except json.JSONDecodeError:
        raise StudyError(f"max_entries: expected a number or a JSON object, got {text!r}") from None


def _names(text):
    return [x.strip() for x in str(text or "").replace(";", ",").split(",") if x.strip()]


def _variables(text):
    """The declarations: a JSON list/object, or the path of a JSON file holding one."""
    if not str(text or "").strip():
        raise StudyError("no variables given: pass variables='[{\"var\": \"trk.trkqual\", \"type\": \"lower\", "
                         "\"range\": [0, 1]}]' (or the path of a JSON file with that list), see docs/optimize.md")
    t = str(text).strip()
    if t[0] not in "[{" and os.path.isfile(os.path.expanduser(t)):
        with open(os.path.expanduser(t)) as f:
            return json.load(f)
    try:
        return json.loads(t)
    except json.JSONDecodeError as e:
        raise StudyError(f"variables is neither a JSON list nor an existing file ({e})") from None


def free_out_set(files, in_set, start=5000):
    """A set number not used by any `<kind>_<n>` directory of Ana/Hist in the files (the out_set of the checks)."""
    import uproot
    used = set()
    for path in files:
        with uproot.open(path) as f:
            hist = f["Ana/Hist"]
            for key in hist.keys(cycle=False, recursive=False):
                m = re.fullmatch(r"(?:trk|trs|sys|evt|crv)_(\d+)", key)
                if m:
                    used.add(int(m.group(1)))
    n = start
    while n in used:
        n += 1
    return str(n)


@study
def optimize_selection(model, workdir, variables="", in_set="", window="", observable="trk_p", fom="s_over_sqrt_b", step=0.01,
                       end_eff=0.3, n_random=5, n_grid=0, split=True, top_n=5, seeds="", samples="", flat_samples="",
                       flat_window="", sidebands="", sideband_extrap=None, overrides="", base_selections="", base_set="",
                       first_id=9500, name_prefix="opt", check_top_n=0, check_out_set="", jobs=2, cl=0.90, data="asimov",
                       mask_channels="", extra_args="", timeout=300, preselection="legacy", flavour="auto", max_entries="",
                       outputs="all", crosscheck_top_n=1):
    """Optimize cuts on the per-event trees of the sample files of a config, ranked by a figure of merit.

    `model` is a config-builder JSON config: its samples (files, normalization from the Norm trees or explicit numbers) with
    the `signal` flags give the signal and background weights (tree weight x sample normalization); `in_set` is the
    selection set whose `trs_<set>/tree` is read (default: the set of the config's channel). `variables` declares the cuts
    (JSON list of {var|branch, type, range, [step], [side], [condition]}; docs/optimize.md). The signal region is `window` on
    `observable` (default: the channel's observable range). With `split` the even events train and the odd ones test.
    Writes candidates.json (cuts, FoMs on both halves and all events, yields per sample, C++ cut strings) and
    selections.json (a `mu2eevtana.selections/1` file, one set per candidate with ids from `first_id`, validated by
    Mu2eEvtAna's loader; `base_selections`/`base_set` prepend the cuts of an existing JSON set). With `check_top_n` > 0 the
    best candidates also go through `selection_test` (refill, model, limits): `limit_exp_0_c<rank>`. The checks refill
    the files for all candidates in one pass (minimal output files) and run the models and limits `jobs` at a time.

    `preselection`: fixed cuts applied to all samples before the optimization (default `legacy` = the cuts of
    optimize_selection_fast.C; `none`; or a JSON list of cuts, where the string "legacy" inside the list expands to the
    defaults); they are written into the selection sets, the C++ refill strings and candidates.json, and the efficiencies
    are relative to them. `flavour` (mumem|mumep|auto) selects the legacy charge and mu- -> e- only cuts.
    `max_entries`: weight-preserving thinning, a number (signal samples; legacy 100000) or a JSON object
    {sample|signal|background|all: n}: the first n tree entries are read and the weights scaled by N_total / n.

    `outputs` (comma list of roc|validation|summary|strings, `all`, `none`; default all): the legacy-style files in the
    work directory: roc.png/roc_grid.png, cut_validation.txt and cut_validation_c<rank>.txt, summary.txt, cut_strings.txt and
    top_candidates.txt. `crosscheck_top_n` (default 1, 0 = off): S, B and the per-sample yields of the best N candidates are
    recomputed from the trees with ROOT RDataFrame and the C++ cut strings (crosscheck.txt); a mismatch is a warning."""
    from .. import optimize as op
    from .. import optimize_outputs as oo

    try:
        out_groups = oo.parse_outputs(outputs)
    except ValueError as e:
        raise StudyError(str(e)) from None
    crosscheck_top_n = max(int(crosscheck_top_n or 0), 0)
    top_n = max(int(top_n), int(check_top_n), 1)
    try:
        specs = op.parse_variables(_variables(variables))
        win = _list(window, "window", 2)
        flat_w = _list(flat_window, "flat_window", 2)
        sides = _list(sidebands, "sidebands") if sidebands and str(sidebands).strip() else None
        if sides and not isinstance(sides[0], (list, tuple)):
            raise StudyError("sidebands: give a list of [lo, hi] pairs, e.g. [[87, 90], [93, 97]]")
        seed_list = json.loads(seeds) if str(seeds or "").strip() else None
        ov = {}
        import shlex
        for tok in shlex.split(overrides or ""):
            if "=" not in tok:
                raise StudyError(f"override {tok!r} is not of the form key=value")
            k, v = tok.split("=", 1)
            ov[k.strip()] = v
        ds = op.load_dataset(model, specs, set_id=in_set or None, window=win, observable=observable, overrides=ov,
                             samples=_names(samples) or None, flat_samples=_names(flat_samples), flat_window=flat_w,
                             sidebands=sides, sideband_extrap=sideband_extrap, preselection=_presel(preselection),
                             flavour=flavour or "auto", max_entries=_max_entries(max_entries))
        # the arrays must exist as branches: checked at load (a missing branch is an OptimizeError there)
        res = op.optimize(ds, fom=fom, sideband_extrap=sideband_extrap if sides else None, step=step, end_eff=end_eff,
                          n_random=n_random, n_grid=n_grid, split=split, top_n=top_n, seeds=seed_list)
        cands = res["candidates"]
        sel = op.selection_json(cands, first_id, name_prefix=name_prefix, base=base_selections or None,
                                base_set=base_set or None, preselection=ds.info["preselection"])
    except op.OptimizeError as e:
        raise StudyError(str(e)) from None
    except json.JSONDecodeError as e:
        raise StudyError(f"cannot read a JSON parameter: {e}") from None

    for k, c in enumerate(cands):
        c["set_id"] = int(first_id) + k
    sel_path = os.path.join(workdir, "selections.json")
    runner.write_json(sel_path, sel)
    meta, warnings = {}, []
    if not base_selections:
        warnings.append("selections.json holds only the optimized cuts: the trees contain the candidates that passed the "
                        f"selection of set {ds.info['set']}, so a JSON set must add that selection (base_selections/base_set)")
    files = [sel_path]
    grid_points = res.pop("grid_points", None)
    res_plot = dict(res, grid_points=grid_points)
    cc = None
    if crosscheck_top_n or out_groups:
        try:
            files_out, cc = oo.write_outputs(res_plot, ds, workdir, out_groups, crosscheck_top_n)
        except RuntimeError as e:                       # ROOT missing: the other outputs are written without it
            warnings.append(str(e))
            files_out, cc = oo.write_outputs(res_plot, ds, workdir, out_groups, 0)
        files += files_out
        if cc is not None:
            meta["crosscheck_ok"] = cc["ok"]
            meta["crosscheck_max_rel_diff"] = cc["max_rel_diff"]
            for row in cc["rows"]:
                cands[row["rank"] - 1]["crosscheck"] = {k: v for k, v in row.items() if k != "cpp"}
            if not cc["ok"]:
                warnings.append(f"tree cross-check MISMATCH (max relative difference {cc['max_rel_diff']:.2e}, tolerance "
                                f"{cc['tolerance']:g}): the numpy yields differ from the trees with the C++ cut strings; see crosscheck.txt")

    if int(check_top_n) > 0:
        parts = op._norm_parts(model, ov, _names(samples) or None)[0]
        paths = [p for plist in parts.values() for p, _ in plist]
        out_set = check_out_set or free_out_set(paths, ds.info["set"])
        checked = cands[:int(check_top_n)]
        # the checks need the limit, not the pre-fit figures (they cost ~2 s per candidate): plots=0 unless the overrides say
        check_ov = overrides if re.search(r"(^|\s)plots=", overrides or "") else f"{overrides or ''} plots=0".strip()
        wds = [os.path.join(workdir, f"check_c{c['rank']}") for c in checked]
        # one refill pass for all the candidates (one event loop per file), minimal output files, models and limits in parallel
        results = check_candidates(model, [dict(workdir=wd, cut=c["cpp"]) for wd, c in zip(wds, checked)],
                                   in_set=ds.info["set"], out_set=out_set, overrides=check_ov, jobs=jobs, cl=cl, data=data,
                                   mask_channels=mask_channels, extra_args=extra_args, timeout=timeout)
        for c, wd, r in zip(checked, wds, results):
            c["check"] = dict(status=r["status"], message=r["message"], workdir=wd)
            if r["status"] == "success":
                for key in ("limit_exp_m1", "limit_exp_0", "limit_exp_p1"):
                    if key in r["metadata"]:
                        c["check"][key] = r["metadata"][key]
                        meta[f"{key}_c{c['rank']}"] = r["metadata"][key]
                for key, val in r["metadata"].items():
                    if key.startswith("eff_"):
                        c["check"][key] = val
                for key in ("dropped_processes", "narrowed_fit_ranges"):
                    if r["metadata"].get(key):
                        c["check"][key] = r["metadata"][key]
                        warnings.append(f"check of candidate {c['rank']}: {key}: " + "; ".join(
                            f"{d['channel']}/{d['process']} ({d['reason']})" for d in r["metadata"][key]))
            else:
                warnings.append(f"check of candidate {c['rank']} failed: {r['message']}")
        thinned = sorted(n for n, t in ds.info["thinning"].items() if t.get("entries_used", 0) < t.get("entries_total", 0))
        meta["check_statistics"] = ("full input trees" + (f" (the scan thinned {', '.join(thinned)}; the checks do not)"
                                                           if thinned else ""))
        done = [c for c in cands if c.get("check", {}).get("limit_exp_0") is not None]
        if done:
            best = min(done, key=lambda c: c["check"]["limit_exp_0"])
            meta["best_limit_exp_0"] = best["check"]["limit_exp_0"]
            meta["best_limit_rank"] = best["rank"]
            meta["limit_exp_0"] = best["check"]["limit_exp_0"]

    out = dict(set=ds.info["set"], window=ds.info["window"], observable=observable, samples=ds.info["samples"],
               signal_samples=[n for n, s in ds.signal.items() if s], preselection=ds.info["preselection"],
               thinning=ds.info["thinning"], baseline=res["baseline"], settings={
                   k: res[k] for k in ("fom", "step", "end_eff", "n_random", "split", "rank_by", "greedy_steps")},
               sideband_extrap=sideband_extrap if sides else None, selections_file=sel_path, candidates=cands)
    if "grid" in res:
        out["grid"] = res["grid"]
    out["path"] = res["path"]
    cand_path = os.path.join(workdir, "candidates.json")
    runner.write_json(cand_path, out)
    files.append(cand_path)
    best = cands[0]
    meta.update(fom_train=best["fom_train"], fom_test=best["fom_test"], fom_full=best["fom_full"], s=best["s"], b=best["b"],
                eff=best["eff"], fom_baseline=res["baseline"]["fom"], n_candidates=res["n_candidates"],
                n_events=int(ds.events.size))
    msg = (f"{res['n_candidates']} candidates; best ({fom}): train {best['fom_train']:.5g}, test {best['fom_test']:.5g} "
           f"(no cuts: {res['baseline']['fom']:.5g}), S = {best['s']:.5g}, B = {best['b']:.5g}, signal efficiency "
           f"{best['eff']:.3f}; cut: {best['cpp']}")
    return result("success", msg, files=files, warnings=warnings, set=ds.info["set"], selections_file=sel_path,
                  candidates_file=cand_path, best_cut=best["cpp"], **meta)
