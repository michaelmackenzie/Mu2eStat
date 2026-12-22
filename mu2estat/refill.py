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

With `keep="all"` (the default of `refill`) the output is a byte copy of the input plus these additions: everything else,
`Ana/data/Norm` included, stays as in the input file. With `keep="minimal"` it is a new file that holds only `Ana/data/*`
(the Norm tree and the other trees there), the TNamed records `Ana/sets` and `Ana/selection_config`, the new sets with their
`Ana/refill_<out_set>`, and the `Ana/Hist` directories listed in `keep_sets` (names or set ids): the check stage of
`selection_test` derives that list from the config (`config_builder.config_hist_dirs`). `refill_multi` refills the same files
for several plans at once: all the cuts of all plans are computed in one event loop per input tree.
The cut is a C++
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

KEEP_MODES = ("all", "minimal")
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
            info[(i, o)] = dict(branches=branches, entries=int(tree.GetEntries()),
                                has_sys=_subdir(hist, f"sys_{i}") is not None)
        info["_hist_dirs"] = sorted({k.GetName() for k in hist.GetListOfKeys()})
        return info
    finally:
        f.Close()


def _fill_template(ROOT, tmpl, name_title_set):
    h = tmpl.Clone(tmpl.GetName())
    h.SetDirectory(0)
    h.Reset("ICES")
    h.SetTitle(tmpl.GetTitle().replace(f"trk_{name_title_set[0]}", f"trk_{name_title_set[1]}"))
    return h


def _read_templates(ROOT, src, in_set):
    """{name: TH1} of `trk_<in_set>` in `src` (detached from the file)."""
    f = ROOT.TFile.Open(src)
    d = f.Get(f"Ana/Hist/trk_{in_set}")
    templates = {}
    for k in d.GetListOfKeys():
        obj = k.ReadObj()
        if obj.InheritsFrom("TH1"):
            obj.SetDirectory(0)
            templates[k.GetName()] = obj
    f.Close()
    return templates


_FILLN_DECLARED = []


def _fill_n(ROOT, hist, xaddr, waddr, n):
    """hist.FillN(n, x[, y], w) on the buffers at the addresses `xaddr` (one per axis) and `waddr`. The numpy arrays are not
    passed through PyROOT: it kept a reference to every argument array of a FillN call (22 MB per histogram and candidate
    for a 1.5M-entry tree, 5 GB for a check of 5 candidates)."""
    if not _FILLN_DECLARED:
        ROOT.gInterpreter.Declare("""
        #include "TH1.h"
        #include "TH2.h"
        void mu2estat_filln1(TH1* h, long n, long x, long w) { h->FillN(n, (const double*)x, (const double*)w); }
        void mu2estat_filln2(TH2* h, long n, long x, long y, long w) {
            h->FillN(n, (const double*)x, (const double*)y, (const double*)w); }
        """)
        _FILLN_DECLARED.append(True)
    if len(xaddr) == 1:
        ROOT.mu2estat_filln1(hist, n, xaddr[0], waddr)
    else:
        ROOT.mu2estat_filln2(hist, n, xaddr[0], xaddr[1], waddr)


def _refill_group(ROOT, np, src, in_set, items):
    """Compute the refills of all `items` [(key, spec, treefile)] that cut the tree of `in_set` of the file `src` in ONE
    event loop (one RDataFrame: every cut is a column, every selected tree a lazy Snapshot, the histogram inputs one
    AsNumpy). Returns {key: (hists {name: TH1}, report)}. The result for an item does not depend on the other items."""
    i = in_set
    treepath = f"Ana/Hist/trs_{i}/tree"
    df = ROOT.RDataFrame(treepath, src)
    branches = [str(c) for c in df.GetColumnNames()]
    ok, missing = refillable(branches)
    templates = _read_templates(ROOT, src, i)
    ref = templates.get("p")
    todo = {h: TRACK_HIST_BRANCHES[h] for h in ok if h in templates}
    not_refilled = {h: ("no tree branch" if h not in TRACK_HIST_BRANCHES else "branch missing: " + ", ".join(missing[h]))
                    for h in templates if h not in todo}

    exprs, n = {}, 0

    def col(expr):
        nonlocal n
        if expr in branches:
            return expr
        if expr not in exprs:
            exprs[expr] = f"_rf{n}"
            n += 1
        return exprs[expr]

    cols = {h: ([col(e) for e in hexprs], cond) for h, (hexprs, cond) in todo.items()}
    cond_cols = {c: col(CONDITIONS[c]) for c in {c for _, c in cols.values() if c}}
    tot_entries = df.Count()                       # booked before the loop: they run in it
    tot_sumw = df.Sum(_WEIGHT)
    node_all = df
    for e, name in exprs.items():
        node_all = node_all.Define(name, e)
    # the VERIFY_HISTS inputs need every entry of the tree, the fills only the entries that pass at least one cut: the
    # verification columns are taken lazily over the whole tree (a few columns), everything else (the AsNumpy of all the
    # columns the histograms need, the snapshots of the selected trees) is read only for the union of the cuts
    verify_cols = {c for h in cols if h in VERIFY_HISTS for c in cols[h][0]} | {_WEIGHT}
    takes = {c: node_all.Take[str(node_all.GetColumnType(c))](c) for c in sorted(verify_cols)} if len(verify_cols) > 1 else {}
    node = node_all
    for key, spec, _ in items:
        node = node.Define(f"_rf_pass_{key}", f"(bool)({spec['cut']})")
    node = node.Define("_rf_any", " || ".join(f"_rf_pass_{key}" for key, _, _ in items))
    node = node.Filter("_rf_any", "any cut")        # the shared pre-filter: all later columns see only these entries
    names = {_WEIGHT} | set(cond_cols.values()) | {f"_rf_pass_{key}" for key, _, _ in items}
    for c, _ in cols.values():
        names |= set(c)
    cols_v = ROOT.std.vector("string")()
    for b in branches:
        cols_v.push_back(b)
    opts = ROOT.RDF.RSnapshotOptions()
    opts.fMode = "RECREATE"
    opts.fLazy = True
    snaps = [node.Filter(f"_rf_pass_{key}", "cut").Snapshot("tree", treefile, cols_v, opts)
             for key, _, treefile in items if treefile]       # treefile None: the selected tree is not wanted
    arrays = node.AsNumpy(sorted(names))
    for snap in snaps:
        snap.GetValue()
    total_entries, total_sumw = int(tot_entries.GetValue()), float(tot_sumw.GetValue())
    w_all = arrays[_WEIGHT].astype(np.float64)
    full = {c: np.asarray(t.GetValue(), dtype=np.float64) for c, t in takes.items()}

    def fill(h, c, cond, sel_mask, src_arrays=None, w=None):
        src_arrays = arrays if src_arrays is None else src_arrays
        w = w_all if w is None else w
        mask = sel_mask & src_arrays[cond_cols[cond]].astype(bool) if cond else sel_mask
        xs = [np.ascontiguousarray(src_arrays[x].astype(np.float64)[mask]) for x in c]
        ww = np.ascontiguousarray(w[mask])
        hist = _fill_template(ROOT, templates[h], (i, cur_out[0]))
        if len(ww):
            _fill_n(ROOT, hist, [x.ctypes.data for x in xs], ww.ctypes.data, len(ww))
        return hist

    def contents(hh):
        return np.array([hh.GetBinContent(b) for b in range(hh.GetNcells())])

    cur_out = [None]
    verified = {}                                   # VERIFY_HISTS: does filling the whole tree reproduce the input? (cut-independent)
    for h in cols:
        if h in VERIFY_HISTS:
            c, cond = cols[h]
            cur_out[0] = in_set
            wf = full[_WEIGHT]
            filled = contents(fill(h, c, cond, np.ones(len(wf), dtype=bool), full, wf))
            verified[h] = bool(np.allclose(filled, contents(templates[h]), rtol=1e-6, atol=1e-12))
    out = {}
    for key, spec, _ in items:
        o, cut = spec["out_set"], spec["cut"]
        cur_out[0] = o
        passed = arrays[f"_rf_pass_{key}"].astype(bool)
        w = w_all[passed]
        nr = dict(not_refilled)
        hists, unverified = {}, []
        for h, (c, cond) in cols.items():
            if h in VERIFY_HISTS and not verified[h]:
                nr[h] = "the input histogram is not filled from this branch (older Mu2eEvtAna version)"
                unverified.append(h)
                continue
            hists[h] = fill(h, c, cond, passed)
        rep = dict(in_set=i, out_set=o, cut=cut, entries_in=total_entries, entries_out=int(passed.sum()), sumw_in=total_sumw,
                   sumw_out=float(w.sum()), refilled=sorted(hists), not_refilled=nr, warnings=[])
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
        out[key] = (hists, rep)
    return out


def _refill_one(ROOT, np, src, spec, treefile):
    """Compute the refill of one spec from the file `src`; returns (hists {name: TH1}, report)."""
    return _refill_group(ROOT, np, src, spec["in_set"], [("0", spec, treefile)])["0"]


_HIST_KINDS = ("trk", "trs", "sys", "evt", "crv")


def _normalize_keep(keep, keep_sets):
    if keep not in KEEP_MODES:
        raise RefillError(f"keep must be one of {KEEP_MODES}, got {keep!r}")
    if keep_sets and keep != "minimal":
        raise RefillError("keep_sets only applies to keep='minimal' (keep='all' copies every directory)")
    return keep


def _keep_list(keep_sets, src):
    """The keep_sets entries for the file `src`: a list for every file, or a dict {input file: list}."""
    if not keep_sets:
        return []
    if isinstance(keep_sets, dict):
        return [str(x).strip() for x in keep_sets.get(src, [])]
    if isinstance(keep_sets, str):
        keep_sets = [x for x in keep_sets.replace(";", ",").split(",")]
    return [str(x).strip() for x in keep_sets if str(x).strip()]


def kept_hist_dirs(keep_sets, hist_dirs, out_dirs=(), where=""):
    """The Ana/Hist directories of a file (`hist_dirs`: all its directory names) that a minimal copy keeps: an entry that
    is a set id keeps every `<kind>_<id>` that exists (trk, trs, sys, evt, crv; at least one must exist), a name keeps that
    directory (it must exist). Directories the refill creates (`out_dirs`) are never copied from the input (entries naming
    them are ignored). Sorted list;
    an entry that matches nothing is a RefillError."""
    names, keep, out_dirs = set(hist_dirs), set(), set(out_dirs)
    for e in keep_sets:
        if e in out_dirs or (e.isdigit() and any(d.endswith(f"_{e}") for d in out_dirs)):
            continue                                        # made by the refill, not copied
        if re.fullmatch(r"\d+", e):
            found = {f"{k}_{e}" for k in _HIST_KINDS} & names
        else:
            found = {e} & names
        if not found:
            raise RefillError(f"{where}: keep_sets entry {e!r} matches no histogram directory of the file")
        keep |= found
    return sorted(keep - set(out_dirs))


def _copy_dir_contents(src_dir, dst_dir):
    """Copy every object of a TDirectory (highest cycle of each key) into `dst_dir`; trees with CloneTree, sub-directories
    recursively, everything else as it is."""
    for name in dict.fromkeys(k.GetName() for k in src_dir.GetListOfKeys()):
        obj = src_dir.Get(name)
        if obj.InheritsFrom("TDirectory"):
            _copy_dir_contents(obj, dst_dir.mkdir(name))
        elif obj.InheritsFrom("TTree"):
            dst_dir.cd()
            obj.CloneTree(-1, "fast").Write()
        else:
            dst_dir.WriteTObject(obj, name)


def _add_sets(ROOT, src, srchist, hist, ana, staged, info, copy_variations, results):
    """Write the new sets of `staged` [(spec, hists, treefile, rep)] into the output directories `hist` (Ana/Hist) and
    `ana`; `srchist` is the Ana/Hist directory the sys_<in_set> variations are read from."""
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
        if tmp:
            tdir = hist.mkdir(f"trs_{o}")
            tf = ROOT.TFile.Open(tmp)
            tr = tf.Get("tree")
            if not tr:
                raise RefillError(f"{src}: the selected tree of set {o} was not written")
            tdir.cd()                       # the clone is attached to the current directory
            new = tr.CloneTree(-1)
            new.Write()
            tf.Close()
        if info[(i, o)]["has_sys"] and copy_variations:
            sysd = srchist.Get(f"sys_{i}")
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


def _write_output(ROOT, src, dst, job, staged, info):
    """Write the output file `dst` of one job (`keep` all: a copy of `src` plus the new sets; minimal: only the kept
    objects plus the new sets). Returns the per-set reports."""
    results = []
    part = dst + ".part"
    try:
        if job["keep"] == "all":
            shutil.copyfile(src, part)
            out = ROOT.TFile.Open(part, "UPDATE")
            _add_sets(ROOT, src, out.Get("Ana/Hist"), out.Get("Ana/Hist"), out.Get("Ana"), staged, info,
                      job["copy_variations"], results)
            out.Write("", ROOT.TObject.kOverwrite)
            out.Close()
        else:
            sf = ROOT.TFile.Open(src)
            out = ROOT.TFile.Open(part, "RECREATE")
            out.SetCompressionSettings(sf.GetCompressionSettings())
            ana = out.mkdir("Ana")
            hist = ana.mkdir("Hist")
            data = sf.Get("Ana/data")
            if data:
                _copy_dir_contents(data, ana.mkdir("data"))
            ana.cd()
            for name in ["sets", "selection_config"] + [f"refill_{d.split('_', 1)[1]}" for d in job["kept"]]:
                obj = sf.Get(f"Ana/{name}")
                if obj and obj.InheritsFrom("TNamed"):
                    ana.WriteTObject(obj, name)
            srchist = sf.Get("Ana/Hist")
            for d in job["kept"]:
                _copy_dir_contents(srchist.Get(d), hist.mkdir(d))
            _add_sets(ROOT, src, srchist, hist, ana, staged, info, job["copy_variations"], results)
            out.Write()
            out.Close()
            sf.Close()
        os.replace(part, dst)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return results


def _process_file(ROOT, np, src, jobs, info):
    """Refill `src` for every job [{dst, specs, copy_variations, keep, kept}] with ONE event loop per input tree: the specs
    of all jobs are computed together (`_refill_group`), then each job's output is written. Returns one file report per job."""
    for job in jobs:
        os.makedirs(os.path.dirname(os.path.abspath(job["dst"])), exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="refill_", dir=os.path.dirname(os.path.abspath(jobs[0]["dst"])))
    try:
        by_in = {}
        for ji, job in enumerate(jobs):
            for si, s in enumerate(job["specs"]):
                by_in.setdefault(s["in_set"], []).append(
                    (f"{ji}_{si}", s, os.path.join(tmpdir, f"tree_{ji}_{si}.root") if job.get("trees", True) else None))
        computed, trees = {}, {}
        for i, items in by_in.items():
            computed.update(_refill_group(ROOT, np, src, i, items))
            trees.update({key: tmp for key, _, tmp in items})
        reports = []
        for ji, job in enumerate(jobs):
            staged = [(s, *computed[f"{ji}_{si}"][:1], trees[f"{ji}_{si}"], computed[f"{ji}_{si}"][1])
                      for si, s in enumerate(job["specs"])]
            sets = _write_output(ROOT, src, job["dst"], job, staged, info)
            rep = dict(source=src, output=job["dst"], sets=sets, keep=job["keep"], bytes=os.path.getsize(job["dst"]))
            if job["keep"] == "minimal":
                rep["kept_dirs"] = list(job["kept"])
            reports.append(rep)
        return reports
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def refill_file(src, dst, specs, overwrite=False, copy_variations=False, keep="all", keep_sets=None, trees=True):
    """Refill one file: write `dst` (`keep='all'`: a copy of `src` plus the new sets; 'minimal': see `refill`). Returns the
    report dict. Raises RefillError."""
    import numpy as np
    ROOT = _root()
    specs = _normalize_specs(specs)
    keep = _normalize_keep(keep, keep_sets)
    if os.path.realpath(src) == os.path.realpath(dst):
        raise RefillError(f"the output file {dst} is the input file")
    if os.path.exists(dst) and not overwrite:
        raise RefillError(f"output file {dst} already exists (overwrite=True to replace it)")
    info = _check_file(ROOT, src, specs, overwrite, copy_variations)
    job = dict(dst=dst, specs=specs, copy_variations=copy_variations, keep=keep, trees=trees,
               kept=_kept_for(info, specs, keep, _keep_list(keep_sets, src), src))
    return _process_file(ROOT, np, src, [job], info)[0]


def _kept_for(info, specs, keep, keep_list, src):
    if keep != "minimal":
        return []
    return kept_hist_dirs(keep_list, info["_hist_dirs"], [f"{k}_{s['out_set']}" for s in specs for k in _HIST_KINDS], src)


def refill_multi(files, plans, base_dir=None, overwrite=False):
    """Several refills of the same files in one pass: `plans` is a list of {outdir, specs, [copy_variations], [keep],
    [keep_sets], [trees]} (as the arguments of `refill`; `trees=False`: the selected trs_<out_set> tree is not written, which is
    the dominant cost for a large input tree when only the histograms are used); every input file is read once, all the specs of all the plans are computed in
    ONE event loop per input tree (JIT once, one read of the branches), and each plan gets its own output files
    `<outdir>/<relative path>`. The result of a plan is identical to `refill(files, outdir, specs, ...)` alone.
    Returns a list (one entry per plan) of the per-file reports. All inputs and outputs are checked before anything is
    written; raises RefillError."""
    files = [os.path.abspath(f) for f in files]
    for f in files:
        if not os.path.isfile(f):
            raise RefillError(f"input file {f} does not exist")
    plans = [dict(outdir=p["outdir"], specs=_normalize_specs(p["specs"]), copy_variations=bool(p.get("copy_variations", False)),
                  keep=_normalize_keep(p.get("keep", "all"), p.get("keep_sets")), keep_sets=p.get("keep_sets"),
                  trees=bool(p.get("trees", True))) for p in plans]
    if not plans:
        raise RefillError("no refill plans given")
    paths = [output_paths(files, p["outdir"], base_dir) for p in plans]
    flat = [o for pp in paths for o in pp.values()]
    if len(set(flat)) != len(flat):
        raise RefillError("two refill plans would write the same output file: give every plan its own outdir")
    ROOT = _root()
    import numpy as np
    jobs_by_file = {}
    infos = {}
    for f in files:
        # one check per file for all the specs of all plans (the clash check does not depend on the plan)
        allspecs = [s for p in plans for s in p["specs"]]
        infos[f] = _check_file(ROOT, f, allspecs, overwrite, any(p["copy_variations"] for p in plans))
        jobs = []
        for pi, p in enumerate(plans):
            dst = paths[pi][f]
            if os.path.exists(dst) and not overwrite:
                raise RefillError(f"output file {dst} already exists (overwrite=True to replace it)")
            jobs.append(dict(dst=dst, specs=p["specs"], copy_variations=p["copy_variations"], keep=p["keep"],
                             trees=p["trees"], kept=_kept_for(infos[f], p["specs"], p["keep"], _keep_list(p["keep_sets"], f), f)))
        jobs_by_file[f] = jobs
    out = [[] for _ in plans]
    for f in files:
        for pi, rep in enumerate(_process_file(ROOT, np, f, jobs_by_file[f], infos[f])):
            out[pi].append(rep)
    return out


def refill(files, outdir, specs, base_dir=None, overwrite=False, copy_variations=False, keep="all", keep_sets=None, trees=True):
    """Refill every file of `files` into `outdir` (see the module docstring). `specs` is a list of
    {in_set, out_set, cut}; `base_dir` keeps the relative layout of the input files (else only the base name is used).
    `keep` selects what the output files hold: "all" (default; a byte copy of the input plus the new sets) or "minimal" (a
    new file with only `Ana/data/*` (Norm included), the TNamed records `Ana/sets` and `Ana/selection_config`, the new sets
    with their `Ana/refill_<out_set>`, and the Ana/Hist directories named by `keep_sets`: a list of directory names
    ('trk_10') or set ids (75: every trk/trs/sys/evt/crv directory of that set that exists), or a dict {input file: list}
    for per-file lists; an entry that matches nothing is an error, the directories of the new sets are never copied).
    All files are checked (sets, trees, cut names) before any is written. Returns a list of per-file report dicts
    (entries and weights before/after the cut, refilled and not re-fillable histograms, sanity check, warnings, `keep`,
    `bytes`, `kept_dirs`); raises RefillError. `trees=False` writes no `trs_<out_set>` tree (histograms only)."""
    return refill_multi(files, [dict(outdir=outdir, specs=specs, copy_variations=copy_variations, keep=keep,
                                     keep_sets=keep_sets, trees=trees)], base_dir=base_dir, overwrite=overwrite)[0]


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
