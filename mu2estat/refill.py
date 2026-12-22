"""Tree refill: apply an extra cut to the per-event tree of a Mu2eEvtAna selection set and re-fill the histograms of a new set.

Mu2eEvtAna histogram files (`ConvAna.<func>.<dataset>.m<mode>.root`) hold, under `Ana/Hist/`, the histogram directory
`trk_<set>` and (for the sets that write one) the per-event tree `trs_<set>/tree`, whose `weight` branch is the weight
every histogram of the set was filled with. `refill()` copies each file to the output directory and adds, for every
`{in_set, out_set, cut}`:

  * `trk_<out_set>/`: the histograms of `trk_<in_set>` that can be re-computed from tree branches (the table
    `TRACK_HIST_BRANCHES`), re-filled from the entries that pass `cut` with the tree weight, with the binning and the
    titles of the input histograms (under/overflow included);
  * `trs_<out_set>/tree`: the selected entries (so refills can be chained);
  * `Ana/refill_<out_set>` (TNamed): the provenance (in_set, cut, source file).

Everything else, `Ana/data/Norm` included, stays as in the input file (the output is a copy of it). The cut is a C++
expression of the tree branch names (the TTreeFormula syntax of the old selection_test.py works unchanged); it is
combined with the set's own selection, which is already applied in the tree. The cut is checked against the branches of
the tree before any event is read. Nothing here has defaults for physics quantities: a tree without a `weight` branch is
an error. Re-filling needs PyROOT (RDataFrame) of the Combine environment; there is no Python event loop.
"""

import json
import os
import re
import shutil
import tempfile

# hist name in trk_<set> -> (expression of tree branches giving the fill value(s), condition or None)
# 1-D: the expression is one string; 2-D: a pair (x, y) (the value expressions are always stored as a tuple). The condition (an expression of branches) selects the entries
# the histogram is filled for (Mu2eEvtAna only fills the TSDA histograms of tracks with a TSDA segment).
_TABLE = {
    "p": ("trk_p", None), "p_2": ("trk_p", None), "p_wide": ("trk_p", None), "obs": ("trk_p", None),
    "pExit_diff": ("trk_pexit_diff", None),
    "t0": ("trk_t0", None), "d0": ("trk_d0", None), "dP": ("trk_mc_dp", None),
    "fitCons": ("trk_fitcon", None), "fitCons_log": ("log10(max(1.e-10f, trk_fitcon))", None),
    "fitMomErr": ("trk_momerr", None),
    "tanDip": ("trk_tandip", None), "tanDip_wide": ("trk_tandip", None), "cosTheta": ("trk_cos", None),
    "rMax": ("trk_rmax", None), "nActive": ("trk_nactive", None),
    "trkQual": ("trk_qual", None), "trkQual_1": ("trk_altqual", None),
    "pid": ("trk_pid", None), "pid_1": ("trk_altpid", None), "trkpid": ("trk_trkonlypid", None),
    "cosmic_id": ("trk_cosmicid", None), "clusterE": ("trk_cluster", None),
    "dt": ("trk_dt", None), "ep": ("trk_ep", None),
    "tzslope": ("trk_tzslope", None), "tzslopesig": ("trk_tzslope_sig", None), "ttslope": ("trk_ttslope", None),
    "tzsloperatio": ("trk_tzslope_ratio", None),
    "st_boundary": ("trk_stboundary", None), "st_inters": ("trk_nst_up + trk_nst_down", None),
    "ipa_inters": ("trk_nipa", None), "opa_inters": ("trk_opa", None),
    "tsda_r": ("trk_tsda_r", None),
    "tsda_p": ("trk_tsda_p", "TSDA"), "tsda_pt": ("trk_tsda_pt", "TSDA"), "tsda_cos": ("trk_tsda_cos", "TSDA"),
    "tsda_pr": ("trk_tsda_pr", "TSDA"), "tsda_dt": ("trk_tsda_dt", "TSDA"), "tsda_dp": ("trk_tsda_dp", "TSDA"),
    "tsda_inbounds": ("trk_tsda_inbounds", "TSDA"),
    "tsda_r_vs_cos": (("trk_tsda_cos", "trk_tsda_r"), "TSDA"), "tsda_r_vs_pr": (("trk_tsda_pr", "trk_tsda_r"), "TSDA"),
    "MC_PDG_0": ("trk_mc_pdg", None), "MC_PDG_1": ("fabs(trk_mc_pdg)", None),
    "MC_PSig": ("(trk_momerr > 0.) ? trk_mc_dp / trk_momerr : -999.", None),
    "t0err": ("trk_t0err", None),
}
# Histograms whose fill quantity changed between Mu2eEvtAna versions (t0err: front, now middle, as trk_t0err). They are only
# re-filled when filling them from the whole input tree reproduces the input set's histogram; otherwise they are not re-filled.
VERIFY_HISTS = {"t0err"}
TRACK_HIST_BRANCHES = {h: ((e,) if isinstance(e, str) else tuple(e), c) for h, (e, c) in _TABLE.items()}
# The TSDA histograms are only filled for tracks that intersect the TSDA plane (no intersection: dt = -1e4)
CONDITIONS = {"TSDA": "trk_tsda_dt > -9999.f"}

_WEIGHT = "weight"
_ALLOWED_NAMES = {"abs", "fabs", "sqrt", "log", "log10", "exp", "pow", "min", "max", "sin", "cos", "tan", "atan", "atan2",
                  "floor", "ceil", "isnan", "isinf", "std", "true", "false", "float", "double", "int", "long", "unsigned",
                  "bool", "static_cast", "sinh", "cosh", "tanh", "fmod", "round", "TMath", "Abs", "Sqrt", "Log", "Log10",
                  "Exp", "Power", "Min", "Max", "Sin", "Cos", "Tan", "ATan2", "Floor", "Ceil", "Pi", "TwoPi", "pi",
                  # ROOT::VecOps helpers for the array (std::vector) branches, e.g. Sum(trk_upstream_dts >= 40 && trk_upstream_dts <= 110) == 0
                  "Sum", "Any", "All", "Mean", "Var", "StdDev", "ArgMax", "ArgMin", "Where", "Sort", "Reverse", "Take", "Nonzero",
                  "Concatenate", "Intersect", "Unique", "Product", "DeltaR", "InvariantMass"}


class RefillError(ValueError):
    """A refill request that cannot be carried out (bad cut, unknown branch, existing set, missing tree ...)."""


def _root():
    import ROOT
    ROOT.gROOT.SetBatch(True)
    return ROOT


def cut_branches(cut, branches):
    """Names used in the cut expression that are not branches of the tree (empty: the cut is valid as far as names go)."""
    text = re.sub(r'"(?:[^"\\]|\\.)*"', " ", str(cut))
    text = re.sub(r"\b[A-Za-z_]\w*::", " ", text)                                       # namespaces: std::abs
    names = set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", text))
    return sorted(n for n in names if n not in branches and n not in _ALLOWED_NAMES)


def _idents(expr):
    return set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", expr))


def refillable(branches):
    """({hist: []}, {hist: [missing branches]}): the table histograms that can be re-filled from a tree with these
    branches, and those for which a needed branch is missing."""
    branches = set(branches)
    ok, missing = {}, {}
    for h, (exprs, cond) in TRACK_HIST_BRANCHES.items():
        used = set().union(*(_idents(e) for e in list(exprs) + ([CONDITIONS[cond]] if cond else []))) & _TABLE_BRANCHES
        lacking = sorted(used - branches)
        (missing if lacking else ok)[h] = lacking
    return ok, missing


_TABLE_BRANCHES = {n for ex, c in TRACK_HIST_BRANCHES.values() for e in list(ex) + ([CONDITIONS[c]] if c else [])
                   for n in _idents(e) if n.startswith("trk_")}


def _normalize_specs(specs):
    out, seen = [], set()
    for s in specs:
        for k in ("in_set", "out_set", "cut"):
            if k not in s:
                raise RefillError(f"refill spec {s!r} lacks {k!r} (needs in_set, out_set, cut)")
        spec = dict(in_set=str(s["in_set"]).strip(), out_set=str(s["out_set"]).strip(), cut=str(s["cut"]).strip())
        for k in ("in_set", "out_set"):
            if not re.fullmatch(r"\d+", spec[k]):
                raise RefillError(f"{k} must be a set number, got {spec[k]!r}")
        if not spec["cut"]:
            raise RefillError("empty cut: give a C++ expression of the tree branches, or '1' for no extra cut")
        if spec["out_set"] in seen:
            raise RefillError(f"out_set {spec['out_set']} appears twice in the refill specs")
        seen.add(spec["out_set"])
        out.append(spec)
    if not out:
        raise RefillError("no refill specs given")
    return out


def _rel_path(path, base_dir):
    path = os.path.abspath(path)
    if base_dir:
        rel = os.path.relpath(path, os.path.abspath(base_dir))
        if not rel.startswith(".."):
            return rel
    return os.path.basename(path)


def output_paths(files, outdir, base_dir=None):
    """{input file: output file}: the path relative to base_dir is kept (else the base name); collisions are an error."""
    out = {}
    for f in files:
        o = os.path.join(outdir, _rel_path(f, base_dir))
        if o in out.values():
            raise RefillError(f"two input files would write {o}: give base_dir so that their relative paths differ")
        out[f] = o
    return out


def _subdir(d, name):
    sub = d.Get(name)
    return sub if sub and sub.InheritsFrom("TDirectory") else None


def _check_file(ROOT, path, specs, overwrite, copy_variations):
    """Open `path` for reading; returns per-spec info or raises RefillError."""
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        raise RefillError(f"cannot open {path}")
    try:
        hist = _subdir(f, "Ana/Hist")
        if hist is None:
            raise RefillError(f"{path}: no Ana/Hist directory (not a Mu2eEvtAna histogram file)")
        if not f.Get("Ana/data/Norm"):
            raise RefillError(f"{path}: no Ana/data/Norm tree (the normalization would be lost)")
        info = {}
        for s in specs:
            i, o = s["in_set"], s["out_set"]
            if _subdir(hist, f"trk_{i}") is None:
                raise RefillError(f"{path}: no histogram set trk_{i}")
            tdir = _subdir(hist, f"trs_{i}")
            tree = tdir.Get("tree") if tdir else None
            if not tree:
                raise RefillError(f"{path}: no tree trs_{i}/tree (the set was not filled with trees: add 'trs' to its hists)")
            branches = [b.GetName() for b in tree.GetListOfBranches()]
            if _WEIGHT not in branches:
                raise RefillError(f"{path}: trs_{i}/tree has no '{_WEIGHT}' branch: the histogram weights are unknown")
            clash = [n for n in (f"trk_{o}", f"trs_{o}", f"sys_{o}", f"evt_{o}", f"crv_{o}") if hist.GetListOfKeys().FindObject(n)]
            if clash and not overwrite:
                raise RefillError(f"{path}: out_set {o} already exists ({', '.join(clash)}): choose another set number "
                                  "or pass overwrite=True")
            bad = cut_branches(s["cut"], set(branches))
            if bad:
                raise RefillError(f"{path}: unknown branch name(s) {bad} in the cut {s['cut']!r} for trs_{i}/tree; "
                                  f"the branches are: {', '.join(branches)}")
            info[o] = dict(branches=branches, entries=int(tree.GetEntries()),
                           has_sys=_subdir(hist, f"sys_{i}") is not None)
        return info
    finally:
        f.Close()


def _fill_template(ROOT, tmpl, name_title_set):
    h = tmpl.Clone(tmpl.GetName())
    h.SetDirectory(0)
    h.Reset("ICES")
    h.SetTitle(tmpl.GetTitle().replace(f"trk_{name_title_set[0]}", f"trk_{name_title_set[1]}"))
    return h


def _refill_one(ROOT, np, src, spec, treefile):
    """Compute the refill of one spec from the file `src`; returns (hists {name: TH1}, selected tree temp file, report)."""
    i, o, cut = spec["in_set"], spec["out_set"], spec["cut"]
    treepath = f"Ana/Hist/trs_{i}/tree"
    df = ROOT.RDataFrame(treepath, src)
    branches = [str(c) for c in df.GetColumnNames()]
    ok, missing = refillable(branches)
    # histogram templates of the input set
    f = ROOT.TFile.Open(src)
    d = f.Get(f"Ana/Hist/trk_{i}")
    templates = {}
    for k in d.GetListOfKeys():
        obj = k.ReadObj()
        if obj.InheritsFrom("TH1"):
            obj.SetDirectory(0)
            templates[k.GetName()] = obj
    ref = templates.get("p")
    f.Close()
    todo = {h: TRACK_HIST_BRANCHES[h] for h in ok if h in templates}
    not_refilled = {h: ("no tree branch" if h not in TRACK_HIST_BRANCHES else "branch missing: " + ", ".join(missing[h]))
                    for h in templates if h not in todo}

    base = df.Define("_rf_pass", f"(bool)({cut})")
    sel = base.Filter("_rf_pass", "cut")
    cols, exprs = {}, {}
    n = 0

    def col(expr):
        nonlocal n
        if expr in branches:
            return expr
        if expr not in exprs:
            exprs[expr] = f"_rf{n}"
            n += 1
        return exprs[expr]

    for h, (hexprs, cond) in todo.items():
        cols[h] = ([col(e) for e in hexprs], cond)
    # conditions
    cond_cols = {c: col(CONDITIONS[c]) for c in {c for _, c in cols.values() if c}}
    node = base   # all entries (one event loop with the snapshot); the cut is applied below with the _rf_pass mask
    for e, name in exprs.items():
        node = node.Define(name, e)
    # columns to read
    names = {_WEIGHT, "_rf_pass"} | set(cond_cols.values())
    for c, _ in cols.values():
        names |= set(c)
    names = sorted(names)
    # the selected tree is written in the same event loop (lazy snapshot, executed by AsNumpy)
    cols_v = ROOT.std.vector("string")()
    for b in branches:
        cols_v.push_back(b)
    opts = ROOT.RDF.RSnapshotOptions()
    opts.fMode = "RECREATE"
    opts.fLazy = True
    snap = sel.Snapshot("tree", treefile, cols_v, opts)
    arrays = node.AsNumpy(names)
    snap.GetValue()
    passed = arrays["_rf_pass"].astype(bool)
    n_sel = int(passed.sum())
    w_all = arrays[_WEIGHT].astype(np.float64)
    w = w_all[passed]
    tot_entries = df.Count()
    tot_sumw = df.Sum(_WEIGHT)
    total_entries, total_sumw = int(tot_entries.GetValue()), float(tot_sumw.GetValue())
    def fill(h, c, cond, sel_mask):
        mask = sel_mask & arrays[cond_cols[cond]].astype(bool) if cond else sel_mask
        xs = [np.ascontiguousarray(arrays[x].astype(np.float64)[mask]) for x in c]
        ww = np.ascontiguousarray(w_all[mask])
        hist = _fill_template(ROOT, templates[h], (i, o))
        if len(ww):
            if len(xs) == 1:
                hist.FillN(len(ww), xs[0], ww)
            else:
                hist.FillN(len(ww), xs[0], xs[1], ww)
        return hist

    def contents(hh):
        return np.array([hh.GetBinContent(b) for b in range(hh.GetNcells())])

    hists = {}
    unverified = []
    for h, (c, cond) in cols.items():
        if h in VERIFY_HISTS:
            full, orig = contents(fill(h, c, cond, np.ones_like(passed))), contents(templates[h])
            if not np.allclose(full, orig, rtol=1e-6, atol=1e-12):
                not_refilled[h] = "the input histogram is not filled from this branch (older Mu2eEvtAna version)"
                unverified.append(h)
                continue
        hists[h] = fill(h, c, cond, passed)
    rep = dict(in_set=i, out_set=o, cut=cut, entries_in=total_entries, entries_out=int(n_sel), sumw_in=total_sumw,
               sumw_out=float(w.sum()), refilled=sorted(hists), not_refilled=not_refilled, warnings=[])
    if unverified:
        rep["warnings"].append(f"not re-filled: {', '.join(unverified)}: the input trk_{i} histograms were not filled from the "
                               "tree branch (made with an older Mu2eEvtAna version)")
    if ref is not None:
        flow = ref.Integral(0, ref.GetNbinsX() + 1)
        rep["sanity"] = dict(p_entries=float(ref.GetEntries()), p_integral_with_flow=float(flow),
                             tree_entries=total_entries, tree_sumw=total_sumw,
                             ok=bool(abs(ref.GetEntries() - total_entries) < 0.5
                                     and abs(flow - total_sumw) <= 1e-5 * max(abs(flow), abs(total_sumw), 1e-30)))
        if not rep["sanity"]["ok"]:
            rep["warnings"].append(
                f"trs_{i}/tree (entries {total_entries}, sum of weights {total_sumw:.8g}) does not match trk_{i}/p "
                f"(entries {ref.GetEntries():.0f}, integral with under/overflow {flow:.8g}): the tree is not the "
                "histogram's input, a re-fill would not reproduce the set")
    else:
        rep["warnings"].append(f"trk_{i}/p not found: the tree could not be checked against the histograms")
    return hists, rep


def refill_file(src, dst, specs, overwrite=False, copy_variations=False):
    """Refill one file: write `dst` (a copy of `src` plus the new sets). Returns the report dict. Raises RefillError."""
    import numpy as np
    ROOT = _root()
    specs = _normalize_specs(specs)
    if os.path.realpath(src) == os.path.realpath(dst):
        raise RefillError(f"the output file {dst} is the input file")
    if os.path.exists(dst) and not overwrite:
        raise RefillError(f"output file {dst} already exists (overwrite=True to replace it)")
    info = _check_file(ROOT, src, specs, overwrite, copy_variations)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    results, tmpdir = [], tempfile.mkdtemp(prefix="refill_", dir=os.path.dirname(os.path.abspath(dst)))
    try:
        staged = []
        for s in specs:
            tmp = os.path.join(tmpdir, f"tree_{s['out_set']}.root")
            hists, rep = _refill_one(ROOT, np, src, s, tmp)
            staged.append((s, hists, tmp, rep))
        part = dst + ".part"
        shutil.copyfile(src, part)
        out = ROOT.TFile.Open(part, "UPDATE")
        hist = out.Get("Ana/Hist")
        ana = out.Get("Ana")
        for s, hists, tmp, rep in staged:
            i, o = s["in_set"], s["out_set"]
            for name in (f"trk_{o}", f"trs_{o}", f"sys_{o}"):
                if hist.GetListOfKeys().FindObject(name):
                    hist.Delete(f"{name};*")
            hist.mkdir(f"trk_{o}")
            hist.cd(f"trk_{o}")
            for h in hists.values():
                h.SetDirectory(ROOT.gDirectory)
                h.Write()
            tdir = hist.mkdir(f"trs_{o}")
            tf = ROOT.TFile.Open(tmp)
            tr = tf.Get("tree")
            if not tr:
                raise RefillError(f"{src}: the selected tree of set {o} was not written")
            tdir.cd()                           # the clone is attached to the current directory
            new = tr.CloneTree(-1)
            new.Write()
            tf.Close()
            if info[o]["has_sys"]:
                if copy_variations:
                    sysd = hist.Get(f"sys_{i}")
                    hist.mkdir(f"sys_{o}")
                    hist.cd(f"sys_{o}")
                    for k in sysd.GetListOfKeys():
                        obj = k.ReadObj()
                        if obj.InheritsFrom("TH1"):
                            obj.Write()
                    rep["warnings"].append(f"sys_{o} is a copy of sys_{i}: the variations are those of the original selection, "
                                           "not re-filled with the cut")
                    rep["variations_copied"] = True
            ana.cd()
            ROOT.TNamed(f"refill_{o}", json.dumps(dict(in_set=i, out_set=o, cut=s["cut"], source=os.path.basename(src),
                                                       source_path=os.path.abspath(src)))).Write()
            results.append(rep)
        out.Write("", ROOT.TObject.kOverwrite)
        out.Close()
        os.replace(part, dst)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        if os.path.exists(dst + ".part"):
            os.remove(dst + ".part")
    return dict(source=src, output=dst, sets=results)


def refill(files, outdir, specs, base_dir=None, overwrite=False, copy_variations=False):
    """Refill every file of `files` into `outdir` (see the module docstring). `specs` is a list of
    {in_set, out_set, cut}; `base_dir` keeps the relative layout of the input files (else only the base name is used).
    All files are checked (sets, trees, cut names) before any is written. Returns a list of per-file report dicts
    (entries and weights before/after the cut, refilled and not re-fillable histograms, sanity check, warnings);
    raises RefillError."""
    specs = _normalize_specs(specs)
    files = [os.path.abspath(f) for f in files]
    for f in files:
        if not os.path.isfile(f):
            raise RefillError(f"input file {f} does not exist")
    paths = output_paths(files, outdir, base_dir)
    ROOT = _root()
    for f in files:
        _check_file(ROOT, f, specs, overwrite, copy_variations)
        if os.path.exists(paths[f]) and not overwrite:
            raise RefillError(f"output file {paths[f]} already exists (overwrite=True to replace it)")
    return [refill_file(f, paths[f], specs, overwrite=overwrite, copy_variations=copy_variations) for f in files]


def compare_sets(file_a, set_a, file_b, set_b, rel_tol=0.):
    """Compare the `trk_<set_a>` histograms of `file_a` with the same-named ones of `trk_<set_b>` in `file_b`, over the
    histograms that exist in set_b: every bin including under/overflow, and the entries. Returns {n_hists, identical
    (bin contents equal within rel_tol; entries equal), max_rel_diff, differing: {hist: max rel diff or 'entries'}}."""
    ROOT = _root()
    fa, fb = ROOT.TFile.Open(file_a), ROOT.TFile.Open(file_b)
    try:
        da, db = fa.Get(f"Ana/Hist/trk_{set_a}"), fb.Get(f"Ana/Hist/trk_{set_b}")
        if not da or not db:
            raise RefillError("compare_sets: a histogram directory is missing")
        out = dict(n_hists=0, identical=True, max_rel_diff=0., differing={})
        for k in db.GetListOfKeys():
            hb, ha = k.ReadObj(), da.Get(k.GetName())
            if not hb.InheritsFrom("TH1") or not ha:
                continue
            out["n_hists"] += 1
            worst = 0.
            for i in range(hb.GetNcells()):
                a, b = ha.GetBinContent(i), hb.GetBinContent(i)
                if a != b:
                    worst = max(worst, abs(a - b) / max(abs(a), abs(b)))
            bad = worst > rel_tol
            if ha.GetEntries() != hb.GetEntries():
                out["differing"][k.GetName()] = "entries %g vs %g" % (ha.GetEntries(), hb.GetEntries())
            elif bad:
                out["differing"][k.GetName()] = worst
            out["max_rel_diff"] = max(out["max_rel_diff"], worst)
        out["identical"] = not out["differing"]
        return out
    finally:
        fa.Close()
        fb.Close()
