"""A generic Mu2eStat model builder on synthetic histograms (no input files needed).

    python -m mu2estat build --builder examples/toy_builder.py --param signal_scale=2 --out /tmp/toy

A builder defines `build(outdir, **params) -> model directory` and writes an ordinary Combine model with mu2ecombine.
This one has a Gaussian signal peak and a falling background in a momentum-like window, a log-normal rate nuisance on the
signal, a shape (peak-position shift) nuisance on the signal, and an optional control region that constrains the background
normalization. Every process is scaled by a free `yieldScale` rate parameter (frozen at 1 by default), which the
`livetime_scan` study sets to scan the exposure.

Parameters (all optional; command-line strings are coerced to the types of the defaults):
    signal_scale   expected signal events at r = 1 (default 1)
    bkg_scale      expected background events in the full range (default 20)
    livetime_scale multiplies every yield (default 1; the same as yieldScale, but baked into the histograms)
    window_lo, window_hi   fit window of the signal region (default 100, 110)
    control_region 1 to add a background-dominated control region (default 1)
    bkg_envelope   1 to replace the background template in the signal region by a data-driven function envelope
                   (discretely profiled RooMultiPdf; the signal-region data are blinded around the peak) (default 0)
    mc_stats_auto  1 to use Combine's autoMCStats (default 0)
    seed           random seed of the toy histograms (default 2026)
"""

import os

import numpy as np
import ROOT

import mu2ecombine as mc

DEFAULTS = dict(signal_scale=1., bkg_scale=20., livetime_scale=1., window_lo=100., window_hi=110., control_region=1,
                mc_stats_auto=0, bkg_envelope=0, poi_max=50., seed=2026)


def _hist(name, values, expected, lo=90., hi=120., nbins=300):
    """TH1D of MC values (0.1 bins), normalized to `expected` events."""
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
    lt = float(p["livetime_scale"])

    signal = _hist("toy_signal", rng.normal(104.5, 1.2, 50000), float(p["signal_scale"]) * lt)
    bkg = _hist("toy_bkg", 90. + 30. * rng.beta(1., 3., 100000), float(p["bkg_scale"]) * lt)
    bkg_cr = _hist("toy_bkg_cr", 90. + 30. * rng.beta(1., 3., 100000), 5. * float(p["bkg_scale"]) * lt)

    model = mc.Model("toy", poi_range=(0, float(p["poi_max"])))
    obs = mc.observable("p", float(p["window_lo"]), float(p["window_hi"]), bin_width=0.5, title="p [MeV/c]")
    envelope = bool(int(p["bkg_envelope"]))
    sr = model.channel("sr", obs, data=bkg if envelope else None, blind=(103.5, 106.5) if envelope else None)
    sr.add("signal", signal, signal=True)
    if envelope:
        sr.add("bkg", mc.Envelope(families={"chebychev": (1, 2), "exponential": (1, 2)}))
    else:
        sr.add("bkg", bkg)
    if int(p["control_region"]):
        cr = model.channel("cr", mc.observable("p_cr", 90., 120., bin_width=2., title="p [MeV/c]"))
        cr.add("bkg", bkg_cr)
        if not envelope:
            model.rate_param("k_bkg", processes="bkg")        # one free background normalization in sr and cr
    model.rate_param("yieldScale", processes="*", range=(0., 100.))   # exposure scale; scanned by livetime_scan
    model.shape_shift("pscale", shift=0.05, processes="signal")   # momentum-scale shape nuisance
    model.lnN("lumi", 1.05, processes="signal")
    model.mc_stats(enabled=True, auto=bool(int(p["mc_stats_auto"])))
    os.makedirs(outdir, exist_ok=True)
    model.write(outdir)
    return outdir
