"""Legacy-style outputs of `optimize_selection` (the ones optimize_selection_fast.C writes and prints):

* `cut_strings.txt`: the greedy path, one line per point: efficiency, background fraction, figure of merit gain, cut string.
* `cut_validation.txt`: the path with the efficiency and figure of merit (relative to the preselection) of both halves;
  `cut_validation_c<rank>.txt`: per cut of a candidate, the N-1 and cumulative efficiency/yield of each sample (all, train, test).
* `top_candidates.txt`: the ranked candidates with their metrics and full selections.
* `roc.png`: background rejection and relative figure of merit (train, test) along the greedy path vs signal efficiency;
  `roc_grid.png`: the efficiency-rejection plane with the random grid points, the path and the candidates.
* `crosscheck.txt`: S, B and the per-sample yields of the best candidates recomputed from the trees with the C++ cut strings
  (ROOT RDataFrame) against the numpy result.
* `summary.txt`: what the macro printed: the setup, baseline, path, candidates and cross-check.

`write_outputs(res, ds, workdir, outputs, crosscheck_top_n)` writes them; all return the file paths."""

import os

import numpy as np

OUTPUTS = ("roc", "validation", "summary", "strings")       # the output groups, `outputs="none"` writes none
CROSSCHECK_TOL = 1e-6                                        # relative difference above which the cross-check flags


def parse_outputs(text):
    """The groups named by the `outputs` parameter: a comma list of OUTPUTS, 'all' or 'none'."""
    t = [x.strip().lower() for x in str(text if text is not None else "all").replace(";", ",").split(",") if x.strip()]
    if not t or t == ["none"]:
        return []
    if t == ["all"]:
        return list(OUTPUTS)
    bad = [x for x in t if x not in OUTPUTS]
    if bad:
        raise ValueError(f"outputs: unknown {bad}; choose from {', '.join(OUTPUTS)}, 'all' or 'none'")
    return [x for x in OUTPUTS if x in t]


def _ratio(a, b):
    return a / b if b else float("nan")


def _path_rows(res):
    """Rows of the greedy path: efficiency, rejection and relative FoM of the train (and test) half."""
    base = res["baseline"]
    split = res["split"]
    bt = base["train"] if split else base
    be = base["test"] if split else base
    rows = []
    for pt in res["path"]:
        rows.append(dict(
            eff=_ratio(pt["s_train"], bt["s"]), rej=1. - _ratio(pt["b_train"], bt["b"]),
            fom=_ratio(pt["fom_train"], bt["fom"]), eff_test=_ratio(pt["s_test"], be["s"]),
            rej_test=1. - _ratio(pt["b_test"], be["b"]), fom_test=_ratio(pt["fom_test"], be["fom"]),
            bkg=_ratio(pt["b_train"], bt["b"]), cpp=pt["cpp"]))
    return rows


def _cand_rows(res):
    base = res["baseline"]
    split = res["split"]
    bt = base["train"] if split else base
    be = base["test"] if split else base
    rows = []
    for c in res["candidates"]:
        rows.append(dict(rank=c["rank"], start=c["start"], eff=_ratio(c["s_train"], bt["s"]), fom=_ratio(c["fom_train"], bt["fom"]),
                         eff_test=_ratio(c["s_test"], be["s"]), fom_test=_ratio(c["fom_test"], be["fom"]),
                         rej=1. - _ratio(c["b_train"], bt["b"]), rej_test=1. - _ratio(c["b_test"], be["b"]),
                         eff_all=c["eff"], cpp=c["cpp"], cpp_optimized=c["cpp_optimized"]))
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# text files

def write_strings(res, workdir):
    """cut_strings.txt (the legacy columns: efficiency, background fraction, FoM gain, cut string; train half)."""
    path = os.path.join(workdir, "cut_strings.txt")
    with open(path, "w") as f:
        f.write("# eff_train bkg_fraction_train fom_train/fom_preselection cut_string (greedy path, optimized cuts only)\n")
        for r in _path_rows(res):
            f.write(f"{r['eff']:.6f} {r['bkg']:.6g} {r['fom']:.4f} \"{r['cpp']}\"\n")
    return [path]


def _fmt_yield(x):
    return f"{x:.5g}"


def write_validation(res, workdir):
    """cut_validation.txt (the path) and cut_validation_c<rank>.txt (per-cut yields of each candidate)."""
    files = []
    path = os.path.join(workdir, "cut_validation.txt")
    with open(path, "w") as f:
        f.write("# eff_train fom_train eff_test fom_test rej_train rej_test "
                "(efficiency, figure of merit relative to the preselection and background rejection, greedy path)\n")
        for r in _path_rows(res):
            f.write(f"{r['eff']:.6f} {r['fom']:.4f} {r['eff_test']:.6f} {r['fom_test']:.4f} {r['rej']:.6f} {r['rej_test']:.6f}\n")
    files.append(path)
    for c in res["candidates"]:
        v = c.get("validation")
        if not v:
            continue
        halves = list(v["baseline"])
        path = os.path.join(workdir, f"cut_validation_c{c['rank']}.txt")
        with open(path, "w") as f:
            f.write(f"# candidate {c['rank']} (start {c['start']}): per cut, the yield (and efficiency relative to the "
                    f"preselection) of each sample\n# n_minus_1: all the other cuts applied; cumulative: this cut and the "
                    f"ones before it (variable order). Halves ({', '.join(halves)}) each estimate the full yield.\n")
            f.write(f"# cut: {c['cpp']}\n")
            for h in halves:
                f.write(f"\n[{h}]  samples: " + ", ".join(
                    f"{n}{' (signal)' if v['signal'][n] else ''}" for n in v["samples"]) + "\n")
                f.write(f"{'cut':<22s} {'kind':<10s}" + "".join(f"{n:>22s}" for n in v["samples"]) + "\n")
                base = v["baseline"][h]

                def line(name, kind, y):
                    return f"{name:<22s} {kind:<10s}" + "".join(
                        f"{_fmt_yield(y[n]):>12s} ({_ratio(y[n], base[n]):7.4f})" for n in v["samples"]) + "\n"
                f.write(line("preselection", "baseline", base))
                for row in v["cuts"]:
                    f.write(line(row["name"], "n_minus_1", row["n_minus_1"][h]))
                    f.write(line(row["name"], "cumulative", row["cumulative"][h]))
                f.write(line("all cuts", "total", v["total"][h]))
        files.append(path)
    return files


def write_top(res, workdir):
    """top_candidates.txt: the ranked candidates, their metrics and the full selections."""
    path = os.path.join(workdir, "top_candidates.txt")
    rb = "test" if res["split"] else "train"
    with open(path, "w") as f:
        f.write(f"# Selection candidates ranked by the {rb}-half figure of merit ({res['fom']})\n"
                "# eff and FoM are relative to the preselection; the train half was optimized, the test half was not\n"
                "# selection: the preselection and the optimized cuts (the cut string of the refill)\n\n")
        f.write(f"{'rank':<4s} {'start':<10s} {'eff':>8s} {'fom':>8s} {'eff(test)':>10s} {'fom(test)':>10s} {'rej':>8s}\n")
        for r in _cand_rows(res):
            f.write(f"{r['rank']:<4d} {r['start']:<10s} {r['eff']:8.4f} {r['fom']:8.4f} {r['eff_test']:10.4f} "
                    f"{r['fom_test']:10.4f} {r['rej']:8.4f}\n     selection: {r['cpp']}\n\n")
    return [path]


# ----------------------------------------------------------------------------------------------------------------------
# figures

def _normalized(rows, key, ref=None):
    ref = ref if ref is not None else max([r[key] for r in rows] + [0.])
    return [r[key] / ref if ref > 0 else 0. for r in rows]


def write_roc(res, workdir):
    """roc.png and roc_grid.png (legacy style, matplotlib)."""
    from .studies import _plots
    plt = _plots.plt
    files = []
    rows = _path_rows(res)
    if not rows:
        return files
    fom_name = {"s_over_sqrt_b": r"S/$\sqrt{B}$", "asimov_z": "Asimov Z", "punzi": "Punzi", "expected_ul": "S / N$_{UL}$"}.get(
        res["fom"], res["fom"])
    eff = [1.] + [r["eff"] for r in rows]
    eff_t = [1.] + [r["eff_test"] for r in rows]
    top = max([r["fom"] for r in rows] + [1.])           # legacy: each curve is scaled by its train maximum
    fig, ax = _plots.new_axes()
    ax.plot(eff, [0.] + [r["rej"] for r in rows], color="red", lw=2, label="Background rejection")
    ax.plot(eff, [1. / top] + [r["fom"] / top for r in rows], color="limegreen", lw=2, label=f"{fom_name} (train)")
    if res["split"]:
        ax.plot(eff_t, [1. / top] + [r["fom_test"] / top for r in rows], color="darkgreen", lw=2, ls="--",
                label=f"{fom_name} (test)")
    ax.set_xlim(0., 1.1)
    ax.set_ylim(0., 1.4)
    ax.set_xlabel("Signal efficiency")
    ax.set_ylabel(f"Rejection, relative {fom_name}")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper center", ncol=3, fontsize=10)
    files.append(_plots.save(fig, workdir, "roc").replace(".png", ".png"))
    _drop_pdf(workdir, "roc")

    fig, ax = _plots.new_axes()
    gp = res.get("grid_points")
    if gp is not None and len(gp):
        ax.plot(gp[:, 0], gp[:, 1], ".", color="k", ms=2, alpha=0.5, label="Random selection", rasterized=True)
    ax.plot(eff, [0.] + [r["rej"] for r in rows], color="red", lw=2, label="Greedy path (train)")
    if res["split"]:
        ax.plot(eff_t, [0.] + [r["rej_test"] for r in rows], color="red", lw=2, ls="--", label="Greedy path (test)")
    cands = _cand_rows(res)
    ax.plot([r["eff"] for r in cands], [r["rej"] for r in cands], "*", color="royalblue", ms=14, label="Top candidates (train)")
    if res["split"]:
        ax.plot([r["eff_test"] for r in cands], [r["rej_test"] for r in cands], "*", mfc="none", mec="navy", ms=14,
                label="Top candidates (test)")
    for r in cands:
        ax.annotate(str(r["rank"]), (r["eff"], r["rej"]), textcoords="offset points", xytext=(6, 4), fontsize=10)
    ax.set_xlim(0., 1.1)
    ax.set_ylim(0., 1.3)
    ax.set_xlabel("Signal efficiency")
    ax.set_ylabel("Background rejection")
    ax.grid(True, alpha=0.4)
    ax.legend(loc="upper center", ncol=2, fontsize=10)
    files.append(_plots.save(fig, workdir, "roc_grid"))
    _drop_pdf(workdir, "roc_grid")
    return files


def _drop_pdf(workdir, name):
    p = os.path.join(workdir, name + ".pdf")
    if os.path.exists(p):
        os.remove(p)


# ----------------------------------------------------------------------------------------------------------------------
# ROOT cross-check

def crosscheck(res, ds, top_n=1, tol=CROSSCHECK_TOL):
    """Recompute S, B and the per-sample yields of the best `top_n` candidates (and of the preselection alone) from the trees
    with ROOT RDataFrame and the candidates' C++ cut strings, and compare with the numpy yields. Returns
    {"rows": [...], "max_rel_diff", "ok", "tolerance"}; each row has rank, S/B (numpy, trees), per-sample yields and flags.
    Raises RuntimeError if ROOT is not importable."""
    try:
        import ROOT
    except ImportError as e:                                    # noqa: BLE001
        raise RuntimeError(f"ROOT is not available for the cross-check ({e})") from None
    info = ds.info
    pre = info["preselection"].get("cpp", "1") or "1"
    obs = info["observable"]
    wlo, whi = info["window"]
    flat = set(info.get("flat_samples") or [])
    fw = info.get("flat_window")
    cands = res["candidates"][:max(0, int(top_n))]
    # selections: None = preselection only, then the candidates
    cuts = [pre] + [c["cpp"] for c in cands]
    ROOT.gROOT.SetBatch(True)
    totals = {n: np.zeros(len(cuts)) for n in ds.names}
    for rec in info["files"]:
        name = rec["sample"]
        isflat = name in flat
        lo, hi = (fw if isflat else (wlo, whi))
        scale = rec["weight"] * ((whi - wlo) / (hi - lo) if isflat and not ds.signal[name] else 1.)
        df = ROOT.RDataFrame(f"Ana/Hist/trs_{info['set']}/tree", rec["path"])
        if rec["read"] < rec["entries"]:
            df = df.Range(0, rec["read"])
        df = df.Define("_w_chk", f"double(weight) * {scale!r}")
        win = f"({obs} >= {lo!r} && {obs} <= {hi!r})"
        sums = [df.Filter(f"({c}) && {win}").Sum("_w_chk") for c in cuts]
        for i, s in enumerate(sums):
            totals[name][i] += s.GetValue()
    rows, worst = [], 0.
    for i in range(len(cuts)):
        if i == 0:
            continue
        c = cands[i - 1]
        per = []
        for n in ds.names:
            np_y, root_y = c["yields"][n], float(totals[n][i])
            d = abs(root_y - np_y) / max(abs(np_y), abs(root_y), 1e-300) if (np_y or root_y) else 0.
            per.append(dict(sample=n, numpy=np_y, root=root_y, rel_diff=d, ok=bool(d <= tol)))
        s_root = sum(totals[n][i] for n in ds.names if ds.signal[n])
        b_root = sum(totals[n][i] for n in ds.names if not ds.signal[n])
        ds_, db_ = [abs(s_root - c["s"]) / max(abs(c["s"]), 1e-300), abs(b_root - c["b"]) / max(abs(c["b"]), 1e-300)]
        d_max = max([p["rel_diff"] for p in per] + [ds_, db_])
        worst = max(worst, d_max)
        rows.append(dict(rank=c["rank"], s_numpy=c["s"], s_root=float(s_root), b_numpy=c["b"], b_root=float(b_root),
                         rel_diff_s=ds_, rel_diff_b=db_, samples=per, max_rel_diff=d_max, ok=bool(d_max <= tol), cpp=c["cpp"]))
    base_np = res["baseline"]
    s0 = sum(totals[n][0] for n in ds.names if ds.signal[n])
    b0 = sum(totals[n][0] for n in ds.names if not ds.signal[n])
    d0 = max(abs(s0 - base_np["s"]) / max(abs(base_np["s"]), 1e-300), abs(b0 - base_np["b"]) / max(abs(base_np["b"]), 1e-300))
    worst = max(worst, d0)
    return dict(rows=rows, baseline=dict(s_numpy=base_np["s"], s_root=float(s0), b_numpy=base_np["b"], b_root=float(b0),
                                         max_rel_diff=d0, ok=bool(d0 <= tol)),
                max_rel_diff=worst, ok=bool(worst <= tol), tolerance=tol)


def write_crosscheck(cc, workdir):
    path = os.path.join(workdir, "crosscheck.txt")
    with open(path, "w") as f:
        f.write("# Yields recomputed from the trees (ROOT RDataFrame, the C++ cut strings) vs the numpy optimizer; "
                f"mismatch if the relative difference > {cc['tolerance']:g}\n")
        b = cc["baseline"]
        f.write(f"preselection only: S numpy {b['s_numpy']:.8g} trees {b['s_root']:.8g}; B numpy {b['b_numpy']:.8g} "
                f"trees {b['b_root']:.8g}  -> {'OK' if b['ok'] else 'MISMATCH'} (max rel diff {b['max_rel_diff']:.2e})\n")
        for r in cc["rows"]:
            f.write(f"candidate {r['rank']}: S numpy {r['s_numpy']:.8g} trees {r['s_root']:.8g}; B numpy {r['b_numpy']:.8g} "
                    f"trees {r['b_root']:.8g}  -> {'OK' if r['ok'] else 'MISMATCH'} (max rel diff {r['max_rel_diff']:.2e})\n")
            for p in r["samples"]:
                f.write(f"    {p['sample']:<12s} numpy {p['numpy']:.8g} trees {p['root']:.8g} "
                        f"rel diff {p['rel_diff']:.2e}{'' if p['ok'] else '  <-- MISMATCH'}\n")
            f.write(f"    cut: {r['cpp']}\n")
        f.write(f"\nOverall: {'all agree' if cc['ok'] else 'MISMATCH'} (max rel diff {cc['max_rel_diff']:.2e})\n")
    return [path]


# ----------------------------------------------------------------------------------------------------------------------
# summary

def write_summary(res, ds, workdir, cc=None, files=()):
    path = os.path.join(workdir, "summary.txt")
    info = ds.info
    base = res["baseline"]
    L = []
    L.append(f"Optimization of set {info['set']}: {res['fom']} in {info['observable']} {info['window'][0]:g} - {info['window'][1]:g}"
             f" ({'train/test split by event parity' if res['split'] else 'no split'})")
    pre = info.get("preselection", {})
    L.append(f"Preselection: {pre.get('cpp', '1')}")
    for n, s in info["samples"].items():
        th = info["thinning"].get(n)
        L.append(f"  {n:<12s} {'signal    ' if s['signal'] else 'background'} entries {s['entries']}, read {s['read']}, "
                 f"preselected {s['preselected']}, kept {s['kept']}, sum of weights {s['sum_weights']:.6g}"
                 + (f", thinned x{th['weight_scale']:.4g}" if th and th["weight_scale"] != 1. else "")
                 + (" (flat)" if s.get("flat") else ""))
    L.append(f"Loaded {ds.events.size} events")
    L.append(f"No cuts: N(signal) = {base['s']:.6g}, N(background) = {base['b']:.6g}, FoM = {base['fom']:.6g}")
    if res["split"]:
        for h in ("train", "test"):
            L.append(f"  {h:<5s}: N(signal) = {base[h]['s']:.6g}, N(background) = {base[h]['b']:.6g}, FoM = {base[h]['fom']:.6g}")
    rows = _path_rows(res)
    L.append(f"\nGreedy path ({res['greedy_steps']} steps; eff, rejection and FoM gain relative to the preselection):")
    stride = max(1, len(rows) // 25)
    for i, r in enumerate(rows):
        if i % stride == 0 or i == len(rows) - 1:
            L.append(f"  Eff = {r['eff']:.3f}, rejection = {r['rej']:.4f}, gain = {r['fom']:.3f} "
                     f"(test: {r['eff_test']:.3f}, {r['fom_test']:.3f})")
    L.append(f"\nCandidates ({res['n_candidates']} distinct; the top {len(res['candidates'])} listed, ranked by the "
             f"{res['rank_by']}):")
    L.append(f"  {'rank':<4s} {'start':<10s} {'eff':>7s} {'gain':>7s} {'eff(test)':>9s} {'gain(test)':>10s}")
    for r in _cand_rows(res):
        L.append(f"  {r['rank']:<4d} {r['start']:<10s} {r['eff']:7.3f} {r['fom']:7.3f} {r['eff_test']:9.3f} {r['fom_test']:10.3f}")
    best = res["candidates"][0]
    L.append(f"\nBest selection (start {best['start']}): eff = {best['eff']:.3f}, S = {best['s']:.5g}, B = {best['b']:.5g}, "
             f"FoM train {best['fom_train']:.5g}, test {best['fom_test']:.5g} (no cuts {base['fom']:.5g})")
    for c in best["cuts"]:
        edges = ", ".join(f"{k} = {c[k]:.6g}" for k in ("lo", "hi") if k in c)
        L.append(f"  {c['name']:<20s} {c['cut_type']:<6s} {edges}")
    L.append(f"  {best['cpp']}")
    L.append("\nYields of the best selection per sample (no cuts -> cuts):")
    v = best.get("validation")
    for n in ds.names:
        y0 = v["baseline"]["all"][n] if v else float("nan")
        L.append(f"  {n:<12s} {y0:.6g} -> {best['yields'][n]:.6g} ({_ratio(best['yields'][n], y0):.4f})")
    if cc is not None:
        L.append(f"\nTree cross-check (ROOT RDataFrame, tolerance {cc['tolerance']:g}): "
                 f"{'all agree' if cc['ok'] else 'MISMATCH'}; max relative difference {cc['max_rel_diff']:.2e}")
        for r in cc["rows"]:
            L.append(f"  candidate {r['rank']}: N(signal) = {r['s_numpy']:.6g} (trees: {r['s_root']:.6g}), "
                     f"N(background) = {r['b_numpy']:.6g} (trees: {r['b_root']:.6g})")
    if files:
        L.append("\nFiles: " + ", ".join(os.path.basename(f) for f in files))
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return [path]


def write_outputs(res, ds, workdir, outputs=("roc", "validation", "summary", "strings"), crosscheck_top_n=0):
    """Write the requested output groups (see the module docstring); returns (files, crosscheck result or None).
    `crosscheck_top_n` > 0 also runs the ROOT cross-check (a missing ROOT raises RuntimeError)."""
    outputs = list(outputs)
    os.makedirs(workdir, exist_ok=True)
    files = []
    cc = None
    if int(crosscheck_top_n) > 0:
        cc = crosscheck(res, ds, int(crosscheck_top_n))
        files += write_crosscheck(cc, workdir)
    if "strings" in outputs:
        files += write_strings(res, workdir)
        files += write_top(res, workdir)
    if "validation" in outputs:
        files += write_validation(res, workdir)
    if "roc" in outputs:
        files += write_roc(res, workdir)
    if "summary" in outputs:
        files += write_summary(res, ds, workdir, cc, files)
    return files, cc
