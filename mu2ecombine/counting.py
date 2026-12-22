"""Cut-and-count models derived from a shape model: one bin per channel, in the momentum window that maximizes
S / sqrt(S + B) (or a given window), with the shape model's expected yields in it.

    window = mc.window(signal_th1, background_th1)               # (lo, hi) bin edges maximizing S / sqrt(S + B)
    cc, windows = mc.counting_model(model)                       # a Model: cc.write("output/search_cc", shapes=False)
    kappas = mc.window_kappas(results["sr"], "dio", 102., 105.)  # {nuisance: (k_up, k_down)} of one process

The shape uncertainties of a process become log-normal rate uncertainties: the up/down yield ratios in the window (from
the templates, or from the fitted PDF at theta = +-1). They are constrained (unit Gaussian) also where the shape model
gives them a flat prior, because a log-normal cannot be unconstrained. An envelope's yield in the window is its sideband
fit extrapolated into it, with the uncertainty from the fit's covariance matrix (`envN_<channel>`, a log-normal).

The model-level terms of the shape model (log-normal uncertainties, rate parameters, frozen parameters, groups, MC
statistics settings, the POIs, the figure label and the card header) are copied; change them on the returned model.
"""

import numpy as np

from .hist import arrays, as_th1, make, rebin_to
from .model import Model, ModelError, observable


def _bins(signal, background, optimize):
    """The bin range [lo, hi) maximizing S / sqrt(S + B) (arrays of the same length), or the full range."""
    n = len(background)
    if not optimize:
        return 0, n
    best, best_value = (0, n), -1.
    s_cum = np.concatenate([[0.], np.cumsum(signal)])
    b_cum = np.concatenate([[0.], np.cumsum(background)])
    for lo in range(n):
        s = s_cum[lo + 1:] - s_cum[lo]
        b = b_cum[lo + 1:] - b_cum[lo]
        ok = (s > 0.) & (b > 0.)
        if not ok.any():
            continue
        value = np.where(ok, s / np.sqrt(np.where(ok, s + b, 1.)), -1.)
        i = int(np.argmax(value))
        if value[i] > best_value:
            best_value, best = value[i], (lo, lo + i + 1)
    return best


def window(signal, background, optimize=True):
    """(lo, hi): the bin edges of the window of the TH1s `signal` and `background` (the same binning) that maximizes
    S / sqrt(S + B), or the full range of the histograms if optimize is False (or no window has both signal and
    background)."""
    es, s, _ = arrays(as_th1(signal, "signal"))
    eb, b, _ = arrays(as_th1(background, "background"))
    if len(es) != len(eb) or not np.allclose(es, eb):
        raise ModelError("window: signal and background must have the same binning")
    lo, hi = _bins(s, b, optimize)
    return float(es[lo]), float(es[hi])


def _edge_bin(edges, x):
    """Index of the bin edge nearest to x."""
    return int(np.argmin(np.abs(np.asarray(edges) - x)))


def window_kappas(result, process, lo, hi):
    """{nuisance: (k_up, k_down)}: the shape uncertainties of `process` of a built channel (a ChannelResult of
    Model.build()) as rate factors of the window [lo, hi) (edges of the channel; moved to the nearest bin edges), from
    the yields of its up/down templates, or of its fitted PDF at theta = +-1, in the window. Factors that differ from 1 by
    less than 1e-4 are left out; a factor <= 0 (no events in the window) is set to 0.001 with a warning."""
    edges = np.asarray(result.channel.edges, dtype=float)
    return _kappas(result, process, _edge_bin(edges, lo), _edge_bin(edges, hi))


def _kappas(r, p, lo, hi):
    nominal = float(r.expected[p][lo:hi].sum())
    names = dict.fromkeys(e[0] for e in r.effects if e[2] == p and e[1] in ("shape", "ws") and e[0] not in r.free_params)
    if nominal <= 0. or not names:
        return {}
    if p in r.pdfs:
        from .pdfs import bin_fractions
        pdf, norm, obs, edges = r.pdfs[p], r.norms.get(p), r.channel.obs, r.channel.edges
        thetas = {v.GetName(): v for v in pdf.getVariables()}
        if norm is not None:
            thetas.update({v.GetName(): v for v in norm.getVariables()})
    out = {}
    for name in names:
        if p in r.pdfs:
            theta = thetas[name]
            yields = []
            for value in (1., -1.):
                theta.setVal(value)
                k = norm.getVal() if norm is not None else 1.
                yields.append(float(bin_fractions(pdf, obs, edges)[lo:hi].sum()) * r.card_rates[p] * k)
            theta.setVal(0.)
        else:
            yields = [float(arrays(r.templates[f"{p}_{name}{d}"])[1][lo:hi].sum()) for d in ("Up", "Down")]
        kappas = [y / nominal for y in yields]
        if all(abs(k - 1.) < 1e-4 for k in kappas):
            continue
        if min(kappas) <= 0.:
            print(f"  {r.channel.name}/{p}: WARNING: a {name} variation has no events in the window; its rate factor "
                  "is set to 0.001")
            kappas = [max(k, 1e-3) for k in kappas]
        out[name] = tuple(kappas)
    return out


def _resolve_window(spec, default, edges, signal, background, channel):
    """(lo, hi) bin indices of a window specification: 'optimize', 'full', or (lo, hi) in the channel's units."""
    spec = default if spec is None else spec
    if isinstance(spec, str):
        if spec not in ("optimize", "full"):
            raise ModelError(f"channel {channel}: window {spec!r}: use 'optimize', 'full' or (lo, hi)")
        return _bins(signal, background, spec == "optimize")
    try:
        lo, hi = float(spec[0]), float(spec[1])
    except (TypeError, ValueError, IndexError):
        raise ModelError(f"channel {channel}: window {spec!r}: use 'optimize', 'full' or (lo, hi)") from None
    i, j = _edge_bin(edges, lo), _edge_bin(edges, hi)
    if j <= i:
        raise ModelError(f"channel {channel}: the window ({lo:g}, {hi:g}) contains no bin of {edges[0]:g}-{edges[-1]:g}")
    return i, j


def counting_model(model, results=None, windows=None, inputs=None, name=None):
    """Cut-and-count Model of a shape `model`. Returns (cc, windows): `cc` has one bin per channel, `windows` is
    {channel: (lo, hi)} in the observable's units; write it with cc.write(outdir, shapes=False).

    results   {channel: ChannelResult} of model.build() (default: build the model)
    windows   'optimize', 'full', {channel: 'optimize' | 'full' | (lo, hi)}; a (lo, hi) is moved to the nearest bin edges.
              Default: the window maximizing S / sqrt(S + B) in channels with a signal process, the full range in the
              others (control regions).
    inputs    {channel: {process: TH1}}: the process histograms whose relative MC error in the window is the MC
              uncertainty of the yield (rebinned to the channel); default: the relative error the model reports for the
              process in the whole channel. A process without a histogram has none.
    name      name of the new model (default: <name>_cc)"""
    results = model.build() if results is None else results
    cc = Model(name or f"{model.name}_cc", poi=model.default_poi, poi_range=model.pois[model.default_poi])
    for poi, rng in model.pois.items():
        if poi != model.default_poi:
            cc.add_poi(poi, rng)
    cc.figure_label, cc.header = model.figure_label, model.header
    out = {}
    for ch, r in results.items():
        if r.channel.dim == 2:
            raise ModelError(f"channel {ch}: counting models need a 1D channel")
        edges = np.asarray(r.channel.edges, dtype=float)
        zeros = np.zeros(len(edges) - 1)
        signal = sum((r.expected[p] for p in r.processes if r.channel.processes[p].signal), zeros)
        bkg = sum((r.expected[p] for p in r.processes if not r.channel.processes[p].signal), zeros)
        if isinstance(windows, dict):
            spec = windows.get(ch)
        else:
            spec = windows
        default = "optimize" if any(r.channel.processes[p].signal for p in r.processes) else "full"
        lo, hi = _resolve_window(spec, default, edges, signal, bkg, ch)
        xlo, xhi = float(edges[lo]), float(edges[hi])
        out[ch] = (xlo, xhi)
        obs = cc_observable(r, xlo, xhi)
        data = None
        if r.data_source == "data":
            data = make([xlo, xhi], [arrays(r.data)[1][lo:hi].sum()], None, "data_obs")
        channel = cc.channel(ch, obs, data=data, title=r.channel.title)
        for p in r.processes:
            proc = r.channel.processes[p]
            yield_ = float(r.expected[p][lo:hi].sum())
            if inputs is not None and p in inputs.get(ch, {}):
                _, values, variances = arrays(rebin_to(inputs[ch][p], edges))
                total = values[lo:hi].sum()
                rel = float(np.sqrt(variances[lo:hi].sum()) / total) if total > 0. else 0.
            elif inputs is None:
                rel = float(r.mc_rel.get(p, 0.) or 0.)
            else:
                rel = 0.
            env = r.envelope_shapes.get(p)
            env_lnN = None
            if env is not None:
                # the background in the window is the envelope's sideband fit extrapolated into it: its uncertainty is
                # the fit's (sideband count and function parameters), not the MC rate priors
                fit_yield, fit_error = env.window_yield(lo, hi)
                if fit_error is None or fit_yield <= 0.:
                    print(f"  {ch}/{p}: WARNING: no covariance matrix for the envelope fit, no yield uncertainty")
                else:
                    if abs(fit_yield - yield_) > 1e-3 * max(yield_, 1.):
                        raise ModelError(f"{ch}/{p}: window yield {fit_yield:.6g} differs from the model's {yield_:.6g}")
                    env_lnN = 1. + fit_error / fit_yield
                    print(f"    {p}: fit yield {fit_yield:.4g} +- {fit_error:.4g} ({100. * fit_error / fit_yield:.1f}%) "
                          f"-> lnN envN_{ch}")
            channel.add(p, make([xlo, xhi], [yield_], [(rel * yield_) ** 2], p), signal=proc.signal, poi=proc.poi,
                        title=proc.title, color=proc.color)
            if env_lnN is not None:
                cc.lnN(f"envN_{ch}", env_lnN, processes=p, channels=ch)
            for nuisance, (k_up, k_down) in _kappas(r, p, lo, hi).items():
                cc.lnN(nuisance, (k_up, k_down), processes=p, channels=ch)
                print(f"    {p}: {nuisance} -> lnN {k_down:.4f}/{k_up:.4f}")
        print(f"  {ch}: counting window {xlo:.2f}-{xhi:.2f}, N(signal) = {signal[lo:hi].sum():.4f}, "
              f"N(background) = {bkg[lo:hi].sum():.4f}")
    # the model-level terms of the shape model
    for n in model.nuisances:
        if n.kind == "lnN":
            cc.lnN(n.name, n.options["value"], n.processes, n.channels, n.group)
    for pname, procs, chans, init, rng in model.rate_params:
        cc.rate_param(pname, procs, chans, init, rng, frozen=pname in model.frozen)
    cc.mc_stats(**{**model.mcstats, "auto": False})
    for g, members in model.groups.items():
        cc.group(g, list(members))
    return cc, out


def cc_observable(r, xlo, xhi):
    """The one-bin observable [xlo, xhi] named after the channel's observable."""
    return observable(f"{r.channel.obs.GetName()}_cc", edges=[xlo, xhi], title=r.channel.obs.GetTitle())
