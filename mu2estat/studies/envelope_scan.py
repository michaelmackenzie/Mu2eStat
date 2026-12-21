"""Likelihood scans of the signal strength for a discretely profiled background envelope (RooMultiPdf).

The scan is repeated with each envelope function held fixed and with the function index profiled: the profiled curve has
to follow the lowest single-function curve at every point. Each curve is a MultiDimFit grid with --saveNLL, so the absolute
NLL values are comparable between scans.
"""

import os
import re

import numpy as np

from .. import runner
from . import _plots
from ._common import StudyError, apply_extra, need_ok, resolve_model, result, split_args, study, workspace_for

# Not MINIMIZER_multiMin_maskConstraints: masking the constraints during the loop over functions leaves an NLL offset
# behind whenever the parameters change, which accumulates over the points of the profiled-index scan.
SCAN_OPTIONS = ["--cminDefaultMinimizerStrategy=1", "--cminApproxPreFitTolerance", "0.1", "--cminPreScan", "--cminPreFit", "1",
                "--X-rtd", "REMOVE_CONSTANT_ZERO_POINT=1", "--X-rtd", "MINIMIZER_freezeDisassociatedParams",
                "--X-rtd", "MINIMIZER_multiMin_hideConstants", "--saveNLL"]


def envelope_functions(card_dir, card, index):
    """(titles, floating parameter names per function) of the RooMultiPdf selected by the discrete parameter `index`,
    read from the shape workspaces of the card; (None, None) if not found."""
    import ROOT
    from mu2ecombine.combine import load_library
    ROOT.gROOT.SetBatch(True)
    load_library()
    with open(card) as f:
        text = f.read()
    entries = []
    for line in text.splitlines():
        t = line.split()
        if len(t) >= 5 and t[0] == "shapes" and ":" in t[4]:
            entry = (os.path.join(card_dir, t[3]), t[4].split(":")[0])
            if entry not in entries:
                entries.append(entry)
    for path, ws_name in entries:
        f = ROOT.TFile.Open(path)
        ws = f.Get(ws_name) if f else None
        cat = ws.cat(index) if ws else None
        if not cat:
            if f:
                f.Close()
            continue
        observables = ROOT.RooArgSet()
        for data in ws.allData():
            observables.add(data.get(), True)
        for pdf in ws.allPdfs():
            if pdf.InheritsFrom("RooMultiPdf") and pdf.dependsOn(cat):
                pdfs = [pdf.getPdf(i) for i in range(pdf.getNumPdfs())]
                names = [p.GetTitle() or p.GetName() for p in pdfs]
                params = [[v.GetName() for v in p.getParameters(observables)
                           if v.InheritsFrom("RooRealVar") and not v.isConstant()] for p in pdfs]
                f.Close()
                return names, params
        f.Close()
    return None, None


def read_scan(path, index=None):
    """{'best_r', 'best_nll', 'r', 'nll', 'index'}: best fit and grid; nll = nll0 + nll + deltaNLL is absolute."""
    m = runner.parse_multidimfit(path)
    g, b = {k: v[1:] for k, v in m["grid"].items()}, m["best"]   # grid rows exclude the best-fit row
    absolute = g["nll0"] + g["nll"] + g["deltaNLL"] if "nll0" in g else g["deltaNLL"]
    order = np.argsort(g["r"])
    r = g["r"][order]
    return {"best_r": b["r"], "best_nll": b.get("nll0", 0.) + b.get("nll", 0.) if "nll0" in b else 0.,
            "r": r, "nll": absolute[order],
            "index": (g[index][order].astype(int) if index and index in g else np.full(len(r), -1))}


def crossings(r, y, level):
    res = []
    for i in range(1, len(r)):
        if (y[i - 1] - level) * (y[i] - level) < 0.:
            res.append(float(r[i - 1] + (level - y[i - 1]) * (r[i] - r[i - 1]) / (y[i] - y[i - 1])))
    return res


@study
def envelope_scan(model, workdir, index="", npdfs=0, r_range=None, points=20, extra_args="", timeout=300):
    """MultiDimFit r scan per envelope function and with the index profiled."""
    info = resolve_model(model)
    if not info.discrete:
        raise StudyError("the model has no discrete (envelope) parameter")
    index = index or (info.discrete[0] if len(info.discrete) == 1 else "")
    if index not in info.discrete:
        raise StudyError(f"pass index= one of {info.discrete}")
    labels, fparams = envelope_functions(info.directory, info.card, index)
    n = int(npdfs) or (len(labels) if labels else 0)
    if not n:
        raise StudyError("could not read the envelope functions from the workspace; pass npdfs")
    if not labels or len(labels) != n:
        labels, fparams = [f"PDF {i}" for i in range(n)], None
    ws = workspace_for(info, workdir, timeout=timeout)
    lo, hi = info.poi_range
    rr = abs(float(r_range)) if r_range else hi
    grid = ["--algo", "grid", "--points", str(int(points)), "--rMin", repr(-rr), "--rMax", repr(rr)] + SCAN_OPTIONS
    files, errors = [], []
    scans = []
    for i in range(n):
        # With the index fixed, MINIMIZER_freezeDisassociatedParams leaves the parameters of the other functions floating;
        # the likelihood does not depend on them and their zero curvature makes strategy-1 fits fail: freeze them.
        freeze = [index]
        if fparams and len(fparams) == n:
            freeze += [p for j, ps in enumerate(fparams) if j != i for p in ps if p not in fparams[i]]
        r = runner.run_combine(ws, "MultiDimFit", apply_extra(grid + ["--setParameters", f"{index}={i}", "--freezeParameters", ",".join(freeze)],
                                                                  split_args(extra_args)),
                               f"envelope_pdf{i}", workdir, timeout)
        need_ok(r, f"scan with function {i}")
        scans.append(read_scan(r.root_file))
        files += [r.root_file, r.log_path]
    r = runner.run_combine(ws, "MultiDimFit", grid + ["--cminRunAllDiscreteCombinations", "--saveSpecifiedIndex", index],
                           "envelope_total", workdir, timeout)
    need_ok(r, "scan with the index profiled")
    total = read_scan(r.root_file, index)
    files += [r.root_file, r.log_path]
    nll_min = min(min(s["nll"]) for s in scans + [total])
    fig, ax = _plots.new_axes()
    for i, s in enumerate(scans):
        ax.plot(s["r"], 2 * (s["nll"] - nll_min), color=_plots.COLORS[i % 8], label=labels[i])
    ax.plot(total["r"], 2 * (total["nll"] - nll_min), "k--", linewidth=2, label="Envelope (index profiled)")
    ax.set_xlabel(info.poi, loc="right")
    ax.set_ylabel(r"$2\Delta$NLL", loc="top")
    ax.set_ylim(0, 12)
    ax.legend(fontsize=10)
    figure = _plots.save(fig, workdir, "envelope_scan")
    # the profiled curve must follow the lowest single-function curve
    lowest = np.min([np.interp(total["r"], s["r"], s["nll"]) for s in scans], axis=0)
    deviation = float(np.max(2 * np.abs(total["nll"] - lowest)))
    best = [float(2 * (s["nll"].min() - nll_min)) for s in scans]
    meta = {"index": index, "n_functions": n, "functions": labels, "best_fit_r_total": total["best_r"],
            "envelope_max_deviation": deviation, "function_min_2dnll": best, "poi": info.poi,
            "best_function": int(np.argmin(best)), "files_scanned": n + 1}
    return result("success", f"{n} functions; max |2 dNLL| between the profiled and lowest curve: {deviation:.3g}",
                  files=files + [figure], **meta)
