"""Compare two written models (model directories): cards, rates, fits, shapes bin by bin, workspace parameters.

    from mu2estat.compare import compare_models
    report = compare_models("model_a", "model_b")        # a dict; report["identical"], report["shapes"]["max_rel_diff"], ...

Needs ROOT (the shapes and workspaces are read) but not Combine. The same comparison runs as the `compare_models` task
(`python -m mu2estat run compare_models --model A --param other=B`, `python -m mu2estat compare-models A B`, the MCP tool
`compare_models`).

What is compared, with the tolerances `rel_tol` and `abs_tol` (two numbers a, b agree if |b - a| <= abs_tol + rel_tol * max(|a|, |b|)):
  cards       every card (combined.txt and the channel cards) line by line, whitespace-normalized, the numbers to
              max(rel_tol, 1e-5) (cards print 4 to 6 digits); comment lines are reported separately (the lines naming
              the builder and the model are skipped); a card whose lines are the same in a different order is reported
              as `reordered`
  rates       the rate of every process of every channel (model.json), the processes only in one model, the kind of each
              process, and the fit status/function/range/chi2/parameters of the fitted ones
  shapes      every histogram of every shapes/<channel>.root bin by bin (processes and up/down variations)
  workspace   the RooWorkspaces of shapes/<channel>.root: the values of all variables (fitted parameters), the data sets
              bin by bin, the PDFs by name and class and their values on a grid of the observable
`identical` is true if nothing differs beyond the tolerances (comment lines and card line order do not count).
"""

import difflib
import json
import os
import re

import numpy as np

CARD_SKIP = re.compile(r"^#\s*Combine model\b")      # builder and model name lines
GRID = 100


def _norm(line):
    return re.sub(r"\s+", " ", line.strip())


def model_dir(path):
    """The model directory of a directory, a card or a workspace file path."""
    p = os.path.abspath(os.path.expanduser(str(path)))
    d = p if os.path.isdir(p) else os.path.dirname(p)
    if not os.path.isdir(d) or not any(os.path.isfile(os.path.join(d, f)) for f in ("combined.txt", "model.json")):
        raise ValueError(f"{path} is not a model directory (no combined.txt or model.json)")
    return d


def _agree(a, b, rel_tol, abs_tol):
    return abs(b - a) <= abs_tol + rel_tol * max(abs(a), abs(b))


def _rel(a, b, abs_tol):
    """|b - a| / max(|a|, |b|); 0 for two values below abs_tol."""
    m = max(abs(a), abs(b))
    return 0. if m <= abs_tol else abs(b - a) / m


CARD_REL_TOL = 1e-5      # cards print 4 to 6 significant digits


def _num(token):
    try:
        return float(token)
    except ValueError:
        return None


def _line_agree(x, y, tol):
    """(agree, max relative difference of the numbers) of two card lines: the same words and numbers that agree to tol."""
    tx, ty = re.split(r"[\s/]+", x), re.split(r"[\s/]+", y)
    if len(tx) != len(ty):
        return False, 0.
    if " group = " in x and " group = " in y:           # the members of a nuisance group: a set
        return sorted(tx) == sorted(ty), 0.
    worst = 0.
    for a, b in zip(tx, ty):
        if a == b:
            continue
        fa, fb = _num(a), _num(b)
        if fa is None or fb is None:
            return False, worst
        rel = _rel(fa, fb, 1e-12)
        worst = max(worst, rel)
        if rel > tol:
            return False, worst
    return True, worst


def _skeleton(line):
    return re.sub(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", "#", line)


def _card_diff(la, lb, tol):
    """(lines that differ beyond tol as '-a' / '+b', reordered, number of lines that differ only in the last digits, max
    relative difference of those)."""
    sm = difflib.SequenceMatcher(None, la, lb, autojunk=False)
    bad, n_num, worst = [], 0, 0.
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and i2 - i1 == j2 - j1:
            for x, y in zip(la[i1:i2], lb[j1:j2]):
                ok, rel = _line_agree(x, y, tol)
                if ok:
                    n_num, worst = n_num + 1, max(worst, rel)
                else:
                    bad += ["-" + x, "+" + y]
        else:
            bad += ["-" + x for x in la[i1:i2]] + ["+" + y for y in lb[j1:j2]]
    reordered = False
    if bad:
        sa, sb = sorted(la, key=_skeleton), sorted(lb, key=_skeleton)
        if len(sa) == len(sb):
            res = [_line_agree(x, y, tol) for x, y in zip(sa, sb)]
            if all(ok for ok, _ in res):
                reordered, bad = True, []
                n_num, worst = sum(x != y for x, y in zip(sa, sb)), max([r for _, r in res] + [worst])
    return bad, reordered, n_num, worst


def _cards(a, b, max_listed, tol):
    names = sorted({f for d in (a, b) for f in os.listdir(d) if f.endswith(".txt")})
    out, n_diff, n_comment = {}, 0, 0
    for name in names:
        pa, pb = os.path.join(a, name), os.path.join(b, name)
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            out[name] = {"status": "only_a" if os.path.isfile(pa) else "only_b"}
            n_diff += 1
            continue
        la = [_norm(x) for x in open(pa) if not CARD_SKIP.match(x.strip())]
        lb = [_norm(x) for x in open(pb) if not CARD_SKIP.match(x.strip())]
        ca, cb_ = [x for x in la if x.startswith("#")], [x for x in lb if x.startswith("#")]
        la, lb = [x for x in la if x and not x.startswith("#")], [x for x in lb if x and not x.startswith("#")]
        cdiff = [x for x in difflib.unified_diff(ca, cb_, lineterm="", n=0) if not x.startswith(("---", "+++", "@@"))]
        bad, reordered, n_num, worst = _card_diff(la, lb, tol)
        entry = {"status": "differs" if bad else "reordered" if reordered else "identical", "lines": [len(la), len(lb)]}
        if n_num:
            entry["n_lines_differing_in_last_digits"], entry["max_rel_diff"] = n_num, worst
        if bad:
            entry["n_diff"] = len(bad)
            entry["diff"] = [x[:200] for x in bad[:max_listed]]
            n_diff += 1
        if cdiff:
            entry["comment_diff"] = [x[:200] for x in cdiff[:max_listed]]
            n_comment += 1
        out[name] = entry
    return {"files": out, "n_files_differing": n_diff, "n_files_with_comment_differences": n_comment,
            "number_tolerance": tol}


def _fit_diff(fa, fb, rel_tol, abs_tol):
    """Differences of two fit-info dicts (model.json): {key: (a, b)} for the status fields, chi2 and the worst parameter."""
    out = {}
    for k in ("function", "fit_status", "fit_range", "at_limit", "ndf"):
        if fa.get(k) != fb.get(k):
            out[k] = (fa.get(k), fb.get(k))
    ca, cb_ = fa.get("chi2"), fb.get("chi2")
    if ca is not None and cb_ is not None and not _agree(ca, cb_, rel_tol, abs_tol):
        out["chi2"] = (ca, cb_)
    pa, pb = fa.get("params") or {}, fb.get("params") or {}
    worst = max(((_rel(pa[k], pb[k], abs_tol), k) for k in pa if k in pb and isinstance(pa[k], (int, float))
                 and isinstance(pb[k], (int, float))), default=(0., None))
    if worst[0] > rel_tol:
        out["params"] = (worst[1], worst[0])
    if set(pa) != set(pb):
        out["param_names"] = (sorted(set(pa) - set(pb)), sorted(set(pb) - set(pa)))
    return out


def _rates(a, b, rel_tol, abs_tol, max_listed):
    ja, jb = os.path.join(a, "model.json"), os.path.join(b, "model.json")
    if not (os.path.isfile(ja) and os.path.isfile(jb)):
        return {"available": False, "n_diff": 0, "note": "model.json missing in one of the models"}
    ma, mb = json.load(open(ja))["channels"], json.load(open(jb))["channels"]
    diffs, fits, only_a, only_b, worst, n_proc = [], [], [], [], (0., None), 0
    for ch in sorted(set(ma) | set(mb)):
        if ch not in ma or ch not in mb:
            (only_a if ch in ma else only_b).append(ch)
            continue
        pa, pb = ma[ch]["processes"], mb[ch]["processes"]
        only_a += [f"{ch}/{p}" for p in pa if p not in pb]
        only_b += [f"{ch}/{p}" for p in pb if p not in pa]
        for p in sorted(set(pa) & set(pb)):
            n_proc += 1
            ra, rb = pa[p].get("rate"), pb[p].get("rate")
            if ra is not None and rb is not None:
                rel = _rel(ra, rb, abs_tol)
                if rel > worst[0]:
                    worst = (rel, f"{ch}/{p}")
                if not _agree(ra, rb, rel_tol, abs_tol):
                    diffs.append({"process": f"{ch}/{p}", "a": ra, "b": rb, "rel_diff": rel})
            if pa[p].get("kind") != pb[p].get("kind"):
                diffs.append({"process": f"{ch}/{p}", "kind": [pa[p].get("kind"), pb[p].get("kind")]})
            if "fit" in pa[p] and "fit" in pb[p]:
                d = _fit_diff(pa[p]["fit"], pb[p]["fit"], rel_tol, abs_tol)
                if d:
                    fits.append({"process": f"{ch}/{p}", **d})
            elif ("fit" in pa[p]) != ("fit" in pb[p]):
                fits.append({"process": f"{ch}/{p}", "fit": ("fit" in pa[p], "fit" in pb[p])})
            na, nb = set(pa[p].get("nuisances", [])), set(pb[p].get("nuisances", []))
            if na != nb:
                diffs.append({"process": f"{ch}/{p}", "nuisances_only_a": sorted(na - nb), "nuisances_only_b": sorted(nb - na)})
    return {"available": True, "processes_compared": n_proc, "n_diff": len(diffs) + len(only_a) + len(only_b),
            "max_rel_diff": worst[0], "worst": worst[1], "diffs": diffs[:max_listed], "only_a": only_a, "only_b": only_b,
            "n_fit_diff": len(fits), "fit_diffs": fits[:max_listed]}


def _hist_arrays(h):
    n = h.GetNbinsX()
    return np.array([h.GetBinContent(i) for i in range(1, n + 1)])


def _compare_th1(fa, fb, rel_tol, abs_tol, max_listed):
    names = lambda f: {k.GetName(): k.GetClassName() for k in f.GetListOfKeys()}   # noqa: E731
    ka, kb = names(fa), names(fb)
    ha = {n for n, c in ka.items() if c.startswith("TH1")}
    hb = {n for n, c in kb.items() if c.startswith("TH1")}
    out = {"n_hists": len(ha & hb), "only_a": sorted(ha - hb), "only_b": sorted(hb - ha), "n_diff": 0, "max_rel_diff": 0.,
           "max_abs_diff": 0., "worst": None, "diffs": []}
    for n in sorted(ha & hb):
        x, y = fa.Get(n), fb.Get(n)
        if x.GetNbinsX() != y.GetNbinsX():
            out["diffs"].append({"hist": n, "bins": [x.GetNbinsX(), y.GetNbinsX()]})
            out["n_diff"] += 1
            continue
        va, vb = _hist_arrays(x), _hist_arrays(y)
        d = np.abs(vb - va)
        m = np.maximum(np.abs(va), np.abs(vb))
        rel = np.where(m > abs_tol, d / np.where(m > 0, m, 1.), 0.)
        i = int(np.argmax(rel)) if len(rel) else 0
        if len(rel) and rel[i] >= out["max_rel_diff"]:
            out["max_rel_diff"], out["worst"] = float(rel[i]), {"hist": n, "bin": i + 1, "a": float(va[i]), "b": float(vb[i])}
        out["max_abs_diff"] = max(out["max_abs_diff"], float(d.max()) if len(d) else 0.)
        if np.any(d > abs_tol + rel_tol * m):
            out["n_diff"] += 1
            out["diffs"].append({"hist": n, "max_rel_diff": float(rel.max()), "n_bins": int(np.sum(d > abs_tol + rel_tol * m))})
    out["diffs"] = out["diffs"][:max_listed]
    return out


def _compare_workspace(wa, wb, rel_tol, abs_tol, max_listed):
    import ROOT
    out = {"n_diff": 0}
    va = {v.GetName(): v for v in wa.allVars()}
    vb = {v.GetName(): v for v in wb.allVars()}
    out["variables"] = [len(va), len(vb)]
    out["only_a"], out["only_b"] = sorted(set(va) - set(vb))[:max_listed], sorted(set(vb) - set(va))[:max_listed]
    out["n_only"] = len(set(va) ^ set(vb))
    bad = [(k, va[k].getVal(), vb[k].getVal()) for k in va if k in vb
           and not _agree(va[k].getVal(), vb[k].getVal(), rel_tol, abs_tol)]
    rels = [_rel(va[k].getVal(), vb[k].getVal(), abs_tol) for k in va if k in vb]
    out["max_param_rel_diff"] = max(rels, default=0.)
    out["n_param_diff"] = len(bad)
    out["param_diffs"] = [{"name": k, "a": x, "b": y, "rel_diff": _rel(x, y, abs_tol)} for k, x, y in bad[:max_listed]]
    # data sets bin by bin
    worst, n_ds = 0., 0
    da, db = {d.GetName(): d for d in wa.allData()}, {d.GetName(): d for d in wb.allData()}
    out["datasets"] = [len(da), len(db)]
    for k in sorted(set(da) & set(db)):
        x, y = da[k], db[k]
        if x.numEntries() != y.numEntries():
            n_ds += 1
            continue
        bad_bin = False
        for i in range(x.numEntries()):
            x.get(i)
            y.get(i)
            wx, wy = x.weight(), y.weight()
            worst = max(worst, _rel(wx, wy, abs_tol))
            bad_bin |= not _agree(wx, wy, rel_tol, abs_tol)
        n_ds += bad_bin
    out["dataset_max_rel_diff"], out["n_dataset_diff"] = worst, n_ds + len(set(da) ^ set(db))
    # PDFs: names, classes, values on a grid of the observable of the first data set
    pa = {p.GetName(): p.ClassName() for p in wa.allPdfs()}
    pb = {p.GetName(): p.ClassName() for p in wb.allPdfs()}
    out["pdfs"] = [len(pa), len(pb)]
    out["pdfs_only_a"], out["pdfs_only_b"] = sorted(set(pa) - set(pb))[:max_listed], sorted(set(pb) - set(pa))[:max_listed]
    out["pdf_class_diffs"] = sorted(k for k in pa if k in pb and pa[k] != pb[k])[:max_listed]
    worst_pdf = 0.
    first = next(iter(da.values()), None)
    if first is not None:
        xs = [v for v in first.get() if isinstance(v, ROOT.RooRealVar)]
        if xs:
            xn = xs[0].GetName()
            xa, xb = wa.var(xn), wb.var(xn)
            sa, sb = ROOT.RooArgSet(xa), ROOT.RooArgSet(xb)
            for k in sorted(set(pa) & set(pb)):
                for step in range(GRID):
                    v = xa.getMin() + (xa.getMax() - xa.getMin()) * (step + 0.5) / GRID
                    xa.setVal(v)
                    xb.setVal(v)
                    try:
                        ya, yb = wa.pdf(k).getVal(sa), wb.pdf(k).getVal(sb)
                    except Exception:
                        break
                    if ya > 1e-12 or yb > 1e-12:
                        worst_pdf = max(worst_pdf, _rel(ya, yb, 1e-12))
    out["pdf_max_rel_diff"] = worst_pdf
    for k in ("n_param_diff", "n_dataset_diff", "n_only"):
        out["n_diff"] += out[k]
    out["n_diff"] += len(out["pdfs_only_a"]) + len(out["pdfs_only_b"]) + len(out["pdf_class_diffs"])
    out["n_diff"] += int(worst_pdf > rel_tol)
    return out


def _shapes(a, b, rel_tol, abs_tol, max_listed):
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.FATAL)
    da, db = os.path.join(a, "shapes"), os.path.join(b, "shapes")
    fa = sorted(f for f in os.listdir(da) if f.endswith(".root")) if os.path.isdir(da) else []
    fb = sorted(f for f in os.listdir(db) if f.endswith(".root")) if os.path.isdir(db) else []
    shapes, workspaces = {}, {}
    for name in sorted(set(fa) | set(fb)):
        ch = name[:-5]
        if name not in fa or name not in fb:
            shapes[ch] = {"only_in": "a" if name in fa else "b", "n_diff": 1}
            continue
        x, y = ROOT.TFile.Open(os.path.join(da, name)), ROOT.TFile.Open(os.path.join(db, name))
        try:
            shapes[ch] = _compare_th1(x, y, rel_tol, abs_tol, max_listed)
            wsa = [k.GetName() for k in x.GetListOfKeys() if k.GetClassName() == "RooWorkspace"]
            wsb = [k.GetName() for k in y.GetListOfKeys() if k.GetClassName() == "RooWorkspace"]
            if wsa and wsb:
                workspaces[ch] = _compare_workspace(x.Get(wsa[0]), y.Get(wsb[0]), rel_tol, abs_tol, max_listed)
            elif wsa or wsb:
                workspaces[ch] = {"only_in": "a" if wsa else "b", "n_diff": 1}
        finally:
            x.Close()
            y.Close()
    return shapes, workspaces


def compare_models(a, b, rel_tol=1e-6, abs_tol=1e-12, max_listed=8):
    """Compare the models in directories `a` and `b` (a directory, a card or a workspace path is accepted: its directory
    is used). Returns {identical, verdict, cards, rates, shapes, workspace, ...}; see the module docstring. A section
    that does not apply to the models (a counting model has no shapes) is empty."""
    da, db = model_dir(a), model_dir(b)
    cards = _cards(da, db, max_listed, max(rel_tol, CARD_REL_TOL))
    rates = _rates(da, db, rel_tol, abs_tol, max_listed)
    shapes, workspaces = _shapes(da, db, rel_tol, abs_tol, max_listed)
    sh = {"channels": shapes,
          "n_diff": sum(s.get("n_diff", 0) + len(s.get("only_a", [])) + len(s.get("only_b", [])) for s in shapes.values()),
          "max_rel_diff": max((s.get("max_rel_diff", 0.) for s in shapes.values()), default=0.),
          "max_abs_diff": max((s.get("max_abs_diff", 0.) for s in shapes.values()), default=0.)}
    ws = {"channels": workspaces, "n_diff": sum(w.get("n_diff", 0) for w in workspaces.values()),
          "max_param_rel_diff": max((w.get("max_param_rel_diff", 0.) for w in workspaces.values()), default=0.),
          "n_param_diff": sum(w.get("n_param_diff", 0) for w in workspaces.values()),
          "max_dataset_rel_diff": max((w.get("dataset_max_rel_diff", 0.) for w in workspaces.values()), default=0.),
          "max_pdf_rel_diff": max((w.get("pdf_max_rel_diff", 0.) for w in workspaces.values()), default=0.),
          "n_variables_only_in_one": sum(w.get("n_only", 0) for w in workspaces.values()),
          "n_dataset_diff": sum(w.get("n_dataset_diff", 0) for w in workspaces.values()),
          "n_pdfs_only_in_one_or_class": sum(len(w.get("pdfs_only_a", [])) + len(w.get("pdfs_only_b", [])) + len(w.get("pdf_class_diffs", []))
                                             for w in workspaces.values()),
          "channels_only_in_one": sorted(c for c, w in workspaces.items() if "only_in" in w)}
    problems = []
    if cards["n_files_differing"]:
        problems.append(f"{cards['n_files_differing']} card file(s) differ")
    if rates["n_diff"]:
        problems.append(f"{rates['n_diff']} rate/process difference(s)")
    if rates.get("n_fit_diff"):
        problems.append(f"{rates['n_fit_diff']} fit difference(s)")
    if sh["n_diff"]:
        problems.append(f"{sh['n_diff']} shape histogram(s) differ (max rel {sh['max_rel_diff']:.2e})")
    if ws["n_diff"]:
        bits = []
        if ws["channels_only_in_one"]:
            bits.append(f"workspace only in one model for {', '.join(ws['channels_only_in_one'])}")
        if ws["n_param_diff"]:
            bits.append(f"{ws['n_param_diff']} variable(s) differ (max rel {ws['max_param_rel_diff']:.2e})")
        if ws["n_variables_only_in_one"]:
            bits.append(f"{ws['n_variables_only_in_one']} variable(s) in only one model")
        if ws["n_dataset_diff"]:
            bits.append(f"{ws['n_dataset_diff']} data set(s) differ (max rel {ws['max_dataset_rel_diff']:.2e})")
        if ws["n_pdfs_only_in_one_or_class"] or ws["max_pdf_rel_diff"] > rel_tol:
            bits.append(f"PDFs: {ws['n_pdfs_only_in_one_or_class']} only in one model or of another class, "
                        f"values max rel {ws['max_pdf_rel_diff']:.2e}")
        problems.append("workspace: " + "; ".join(bits or ["differs"]))
    notes = []
    if any(f["status"] == "reordered" for f in cards["files"].values()):
        notes.append("some cards have the same lines in a different order")
    if cards["n_files_with_comment_differences"]:
        notes.append(f"{cards['n_files_with_comment_differences']} card(s) differ in comment lines")
    verdict = ("identical within rel_tol={:g}, abs_tol={:g}".format(rel_tol, abs_tol) if not problems
               else "differ: " + "; ".join(problems))
    return {"a": da, "b": db, "identical": not problems, "verdict": verdict + (" (" + "; ".join(notes) + ")" if notes else ""),
            "tolerance": {"rel_tol": rel_tol, "abs_tol": abs_tol}, "cards": cards, "rates": rates, "shapes": sh,
            "workspace": ws}
