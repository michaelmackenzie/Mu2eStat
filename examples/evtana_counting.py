"""One-channel shape model from Mu2eEvtAna histogram files (an example Mu2eStat builder).

    python -m mu2estat run limits --builder evtana_counting.py --out OUT \
        --build-param hist_files=ConvAna.cnv_ana.cele.root,ConvAna.cnv_ana.dio.root

The normalizations are ILLUSTRATIVE ONLY: `signal_norm` and `background_norm` set the expected number of events of
each sample over the full histogram range, they are not derived from POT, livetime or generator rates. Use this as a
template for the file/histogram plumbing, not for a physics result.

Inputs (all optional if the other way of naming files is used):
    hist_files        comma-separated histogram files; a file whose name contains `signal_match` is signal, the others
                      are background.
    signal_files, background_files   comma-separated files, used instead of / added to hist_files
    hist              histogram path inside each file, relative to Ana/Hist (default trk_9075/obs, the momentum
                      histogram of the first set of Mu2eEvtAna/data/selections/run1a_mumem_example.json)
    window_lo, window_hi   fit window in the histogram's variable (MeV/c); both default to 95 and 105
    bin_width         fit binning (default 0.5); must be a multiple of the histogram's bin width, and the window edges
                      must be bin edges
    signal_norm       expected signal events at signal strength r = 1, over the full histogram range (default 1)
    background_norm   expected background events over the full histogram range (default 20)
    livetime_scale    multiplies both normalizations (default 1)
    signal_scale      multiplies the signal normalization (default 1)
    background_lnN    log-normal uncertainty on the background normalization (default 1.2; 0 disables)
"""

import os

import mu2ecombine as mc

DEFAULTS = dict(hist_files="", signal_files="", background_files="", hist="trk_9075/obs", signal_match="cele",
                window_lo=95., window_hi=105., bin_width=0.5, signal_norm=1., background_norm=20.,
                livetime_scale=1., signal_scale=1., background_lnN=1.2)


def _split(text):
    return [f for f in str(text).replace(";", ",").split(",") if f.strip()]


def _summed(files, hist, name):
    """The sum of the histograms `hist` of the files, as a detached TH1D."""
    total = None
    for path in files:
        h = mc.Mu2eEvtAnaFile(path).hist(hist)
        if total is None:
            total = h.Clone(name)
            total.SetDirectory(0)
        else:
            total.Add(h)
    return total


def _normalized(h, expected):
    if h.Integral() <= 0:
        raise ValueError(f"histogram {h.GetName()} is empty: no events pass the selection")
    h.Scale(expected / h.Integral())
    return h


def build(outdir, **params):
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown parameters {sorted(unknown)}; available: {sorted(DEFAULTS)}")
    p = {**DEFAULTS, **params}
    signal, background = _split(p["signal_files"]), _split(p["background_files"])
    for f in _split(p["hist_files"]):
        (signal if str(p["signal_match"]) in os.path.basename(f) else background).append(f)
    if not signal or not background:
        raise ValueError(f"need signal and background files; got {len(signal)} signal and {len(background)} "
                         f"background (files whose name contains {p['signal_match']!r} are signal)")
    lt = float(p["livetime_scale"])
    sig = _normalized(_summed(signal, p["hist"], "signal"), float(p["signal_norm"]) * float(p["signal_scale"]) * lt)
    bkg = _normalized(_summed(background, p["hist"], "background"), float(p["background_norm"]) * lt)

    model = mc.Model("evtana_counting", poi_range=(0, 1000))
    obs = mc.observable("p", float(p["window_lo"]), float(p["window_hi"]), bin_width=float(p["bin_width"]),
                        title="p [MeV/c]")
    ch = model.channel("sr", obs)
    ch.add("signal", sig, signal=True)
    ch.add("bkg", bkg)
    if float(p["background_lnN"]) > 0:
        model.lnN("bkg_norm", float(p["background_lnN"]), processes="bkg")
    model.mc_stats(enabled=True, auto=False)
    os.makedirs(outdir, exist_ok=True)
    model.write(outdir)
    return outdir
