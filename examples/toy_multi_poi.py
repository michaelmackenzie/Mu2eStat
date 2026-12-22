"""A generic Mu2eStat builder with two signal-strength parameters (POIs) on synthetic histograms.

    python -m mu2estat build --builder examples/toy_multi_poi.py --out /tmp/toy2 [--param bkg_scale=20]

Two signals, `sig_a` (peak at 104.5, POI `r`) and `sig_b` (peak at 101.5, POI `r_b`), on a falling background in one
channel. Run the studies with `--param poi=r_b` to choose the POI (the other one is set to 0 and frozen, or profiled with
`--param other_pois=float`), or with `--param all_pois=1` (limits) for every POI.

Parameters: bkg_scale (background events in the full range, default 20), signal_scale (events per unit of each POI, default
1), poi_max (range of both POIs, default 50), seed (default 2026).
"""

import os

import numpy as np
import ROOT

import mu2ecombine as mc

DEFAULTS = dict(bkg_scale=20., signal_scale=1., poi_max=50., seed=2026)


def _hist(name, values, expected, lo=95., hi=110., nbins=150):
    h = ROOT.TH1D(name, "", nbins, lo, hi)
    h.SetDirectory(0)
    h.Sumw2()
    x = np.ascontiguousarray(values, dtype=float)
    h.FillN(len(x), x, np.full(len(x), expected / len(x)))
    return h


def build(outdir, **params):
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}; available: {sorted(DEFAULTS)}")
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(int(p["seed"]))
    sig_a = _hist("toy_sig_a", rng.normal(104.5, 0.6, 50000), float(p["signal_scale"]))
    sig_b = _hist("toy_sig_b", rng.normal(101.5, 0.6, 50000), float(p["signal_scale"]))
    bkg = _hist("toy_bkg2", 95. + 15. * rng.beta(1., 3., 100000), float(p["bkg_scale"]))
    model = mc.Model("toy2", poi_range=(0, float(p["poi_max"])))
    model.add_poi("r_b", range=(0, float(p["poi_max"])))
    sr = model.channel("sr", mc.observable("p", 95., 110., bin_width=0.5, title="p [MeV/c]"))
    sr.add("sig_a", sig_a, signal=True)
    sr.add("sig_b", sig_b, signal=True, poi="r_b")
    sr.add("bkg", bkg)
    model.lnN("lumi", 1.05, processes="sig_a")
    model.lnN("bkgN", 1.10, processes="bkg")
    os.makedirs(outdir, exist_ok=True)
    model.write(outdir)
    return outdir
