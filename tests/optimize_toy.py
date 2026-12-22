"""Synthetic Mu2eEvtAna histogram files (written with uproot) and a config for the optimizer tests."""

import os

import awkward as ak
import numpy as np

N_GEN = 100000


def make_events(kind, n, seed, set_id=75):
    """Per-event arrays of the toy tree. Signal: p ~ N(104.5, 0.5), high quality, partners (upstream dts) rarely in
    [40, 110]; background: flat p in [100, 110], any quality, many partners inside [60, 100]."""
    rng = np.random.default_rng(seed)
    if kind == "signal":
        p = rng.normal(104.5, 0.5, n)
        qual = rng.uniform(0.4, 1.0, n)
        t0 = rng.uniform(600., 1600., n)
        has = rng.random(n) < 0.3
        lo, hi = 150., 900.                                 # partners far from the window
    else:
        p = rng.uniform(98., 112., n)
        qual = rng.uniform(0., 1.0, n)
        t0 = rng.uniform(300., 1600., n)
        has = rng.random(n) < 0.6
        lo, hi = 55., 100.
    counts = np.where(has, rng.integers(1, 4, n), 0)
    flat = rng.uniform(lo, hi, counts.sum())
    if kind != "signal":                                    # a third of the partners are far away
        far = rng.random(counts.sum()) < 0.3
        flat[far] = rng.uniform(300., 900., far.sum())
    dts = ak.unflatten(flat.astype(np.float32), counts)
    nst = rng.integers(0, 4, n)
    return dict(
        run=np.ones(n, np.uint32), subrun=np.zeros(n, np.uint32), event=np.arange(n, dtype=np.uint32),
        weight=np.ones(n, np.float32), trk_p=p.astype(np.float32), trk_qual=qual.astype(np.float32),
        trk_t0=t0.astype(np.float32), trk_nst_down=nst.astype(np.float32), trk_nst_up=np.zeros(n, np.float32),
        trk_cluster=rng.uniform(-1., 100., n).astype(np.float32),
        trk_pid=rng.uniform(-1., 1., n).astype(np.float32),
        trk_upstream_dts=dts)


def write_file(path, ev, set_id=75, ngen=N_GEN, norm=True, drop=()):
    """Ana/Hist/trk_<set>/{obs,p,trkQual}, Ana/Hist/trs_<set>/tree (scalars + the vector<float> array branch) and
    Ana/data/Norm, written with PyROOT (the files must be readable by the config builder's PyROOT code)."""
    import array
    import ROOT
    ROOT.gROOT.SetBatch(True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = ROOT.TFile(path, "RECREATE")
    hist = f.mkdir("Ana").mkdir("Hist")
    f.mkdir("Ana/data")
    d = hist.mkdir(f"trk_{set_id}")
    d.cd()
    n = len(ev["weight"])
    hs = {"obs": ROOT.TH1F("obs", "p", 100, 70., 120.), "p": ROOT.TH1F("p", "p", 150, 0., 150.),
          "trkQual": ROOT.TH1F("trkQual", "q", 20, 0., 1.)}
    t = hist.mkdir(f"trs_{set_id}")
    t.cd()
    tree = ROOT.TTree("tree", "tree")
    scalars = [k for k, v in ev.items() if k not in drop and not isinstance(v, ak.Array)]
    bufs = {}
    for k in scalars:
        code = "i" if np.asarray(ev[k]).dtype.kind in "ui" else "f"
        bufs[k] = array.array("I" if code == "i" else "f", [0])
        tree.Branch(k, bufs[k], f"{k}/{'i' if code == 'i' else 'F'}")
    vecs = {k: ROOT.std.vector("float")() for k, v in ev.items() if k not in drop and isinstance(v, ak.Array)}
    for k, v in vecs.items():
        tree.Branch(k, v)
    lists = {k: ev[k].to_list() for k in vecs}
    for i in range(n):
        for k in scalars:
            bufs[k][0] = int(ev[k][i]) if bufs[k].typecode == "I" else float(ev[k][i])
        for k, v in vecs.items():
            v.clear()
            for x in lists[k][i]:
                v.push_back(x)
        tree.Fill()
        hs["obs"].Fill(float(ev["trk_p"][i]))
        hs["p"].Fill(float(ev["trk_p"][i]))
        hs["trkQual"].Fill(float(ev["trk_qual"][i]))
    d.cd()
    for h in hs.values():
        h.Write()
    t.cd()
    tree.Write()
    if norm:
        f.cd("Ana/data")
        nt = ROOT.TTree("Norm", "Normalization information")
        ints = dict(ngen=ngen, nntuple=n, nseen=n, nproc=n, proc_ok=1, ngen_ok=1, live_ok=0)
        nb = {k: array.array("q", [int(v)]) for k, v in ints.items()}
        for k in ints:
            nt.Branch(k, nb[k], f"{k}/L")
        live = array.array("d", [0.])
        nt.Branch("livetime", live, "livetime/D")
        nt.Fill()
        nt.Write()
    f.Close()


def toy_config(hist_dir, set_id=75, sig_rate=1e-15, bkg_rate=1e-8):
    return {"schema": "mu2estat.config_builder/2", "name": "toy_opt", "hist_dir": hist_dir,
            "poi": {"range": [-20., 20.]},
            "samples": [{"name": "signal", "title": "Signal", "signal": True, "files": ["signal/sig.root"],
                         "normalization": {"method": "ngen", "npot": 1e18, "rate": sig_rate}},
                        {"name": "dio", "title": "DIO", "files": ["dio/dio.root"],
                         "normalization": {"method": "ngen", "npot": 1e18, "rate": bkg_rate}}],
            "channels": [{"name": "sr", "hist": f"trk_{set_id}/obs",
                          "observable": {"name": "p_sr", "lo": 102., "hi": 107., "bin_width": 1.0, "title": "p [MeV/c]"},
                          "processes": [{"sample": "signal"}, {"sample": "dio"}]}],
            "uncertainties": {"mc_stats": False}}


def make_inputs(root, n_sig=20000, n_bkg=40000, **kw):
    hist = os.path.join(root, "hists")
    sig, bkg = make_events("signal", n_sig, 11), make_events("background", n_bkg, 12)
    write_file(os.path.join(hist, "signal", "sig.root"), sig, **kw)
    write_file(os.path.join(hist, "dio", "dio.root"), bkg, **kw)
    return hist, sig, bkg
