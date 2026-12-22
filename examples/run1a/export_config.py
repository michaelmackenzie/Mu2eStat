#!/usr/bin/env python
"""Write explicit config-builder JSON files (schema mu2estat.config_builder/2) for the Run 1A mu- --> e- / e+ analysis models.

The analysis code (mumep_ana's `samples.py` and `build_model.py`) holds the physics numbers (exposure, rates per POT,
N(generated), events in the datasets) and the per-process choices (which components a channel has, titles, colours, the
signal window, the blind window, the rate uncertainties). This script evaluates them ONCE and writes them as explicit
numbers into a config, so the model can be built, varied and shared without that code:

    python export_config.py --analysis-dir <mumep_ana>/analysis/combine -p mumep -s 40 --rmc-free -o mumep_40_rmcfree.json
    python export_config.py --analysis-dir <mumep_ana>/analysis/combine --all -o <outdir>     # the three example models

`--analysis-dir` (or $MUMEP_ANA_COMBINE_DIR) is the directory with samples.py and build_model.py. It is only read (no
bytecode is written there). Run it in the Combine environment, with Mu2eEvtAna's Mu2ePhysics.C reachable
($MU2EEVTANA_DIR; the numbers come from it through samples.py).

Shapes: the per-component choices of build_model.py (FIT_PDF_TYPE auto) are written as explicit `shape` blocks by
`component_shape()`, the one place that decides them, using build_model.py's own functions (analytic_pdf, shape_fit_range,
the shape sets, UNCUT_SHAPE_SETS): the signal and DIO are templates, the other components binned fits (Chebychev for
cosmic/RPC/pbar with the sparse-MC uniform fallback, endpoint / exp_poly for the RMC, the mu- --> e- RMC fit from 98 MeV/c),
the cosmic shape also uses the CRV-tagged set + 1000. `--functions` (unbinned fits, signal DSCB) and `--rmc-power` /
`--rmc-endpoint` (the spectrum variations and their priors) are exported too. The DIO tail (`tail`: generated spectrum x response
above 102 MeV/c, FIT_TAIL_MODEL=none switches it off) and the cosmic `rate_fallback` are exported. The background envelope (`--envelope`, explicit families and thresholds) and the MDS data samples are exported. The cut-and-count model (`counting`, build_model.py without --no-cc; `--no-counting` leaves it out) is exported too. Control regions (`-c <offsets>`, the sums of 1000/2000/4000 added to each set; `--charge-inverted-range LO HI`) are
channels of their own: the exporter evaluates the region-flag arithmetic (charge of the tracks, which backgrounds, the ranges,
no signal and no blind window in a charge-inverted channel, the observable and histogram names) into explicit channels. A
charge-inverted region makes the RMC rate float (rmcNorm, `--rmc-free` implied) and the RMC spectrum power free (`--rmc-power
auto`, as build_model.py), and the model has no counting block (the study that uses it passes build_model.py `--no-cc`). FIT_* environment variables that build_model.py
reads (FIT_SHAPE_RANGE_<COMP>, FIT_SHAPE_SETS_<COMP>, FIT_RMC_SHAPE, ...) are honoured the same way, so a variant of the
analysis model can be exported. One config per model flavour: there are no variants; `--rmc-free` gives the flavour with a
floating RMC rate (rmcNorm).
"""

import argparse
import fnmatch
import json
import os
import sys

SCHEMA = "mu2estat.config_builder/2"
HIST_DIR = "$CONVANA_HIST_PATH"          # resolved when the model is built (override hist_dir=<dir> to change it)
POI_RANGE = [-50., 50.]                  # build_model.py default (--poi-range)
# ROOT colour indices of build_model.color() (kBlue=600, kMagenta=616, kAzure=860, kGreen=416, kRed=632 and the offsets)
DIO_TAIL_REL_ERROR = 0.2     # build_model.py: mc.replace_tail(h, DIO_TAIL_START, reference, rel_error=0.2)
COLORS = {"signal": 600, "dio": 606, "cosmic": 856, "pbar": 613, "rpc_ext": 410, "rpc_int": 407, "rmc_ext": 625,
          "rmc_ext_0n": 625, "rmc_ext_1n": 627, "rmc_int": 623, "rmc_int_0n": 623, "rmc_int_1n": 624}
EXAMPLES = (("mumem_75", dict(process="mumem", selections=[75], rmc_free=False)),
            ("mumep_40", dict(process="mumep", selections=[40], rmc_free=False)),
            ("mumep_40_rmcfree", dict(process="mumep", selections=[40], rmc_free=True)),
            ("mumep_40_env", dict(process="mumep", selections=[40], rmc_free=False, envelope=True, data_samples=True)),
            # the charge-inverted (e+) RMC control region of the mu- --> e- search, as rmc_constraint_study.py builds it
            # (-c 4000 --charge-inverted-range 94 105 --rmc-endpoint free; the power is free as the 'auto' of a control region)
            ("mumem_75_cr4000", dict(process="mumem", selections=[75], rmc_free=False, control_regions=[4000],
                                     charge_inverted_range=(94., 105.), rmc_endpoint="free")),
            ("mumep_40_cr4000", dict(process="mumep", selections=[40], rmc_free=False, control_regions=[4000])))


class Recorder:
    """Stands in for mu2ecombine.Model to record what the analysis' `rate_uncertainties` declares."""

    def __init__(self):
        self.lnN_, self.rate_params = [], []

    def lnN(self, name, value, processes="*", channels="*", group=None):
        self.lnN_.append(dict(name=name, kappa=value, processes=processes if isinstance(processes, str) else list(processes),
                              group=group))

    def rate_param(self, name, processes, channels="*", init=1., range=(0., 10.), frozen=False):
        self.rate_params.append(dict(name=name, processes=processes, init=init, range=list(range)))


def load_analysis(analysis_dir):
    """Import samples.py and build_model.py of the analysis (read only). Returns (samples, build_model)."""
    analysis_dir = os.path.abspath(analysis_dir or os.environ.get("MUMEP_ANA_COMBINE_DIR", ""))
    if not os.path.isfile(os.path.join(analysis_dir, "samples.py")) or not os.path.isfile(os.path.join(analysis_dir, "build_model.py")):
        sys.exit(f"export_config.py: samples.py and build_model.py not found in {analysis_dir!r}: "
                 "give --analysis-dir (or set MUMEP_ANA_COMBINE_DIR)")
    sys.dont_write_bytecode = True
    sys.path.insert(0, analysis_dir)
    import samples
    import build_model
    return samples, build_model


def _hist_shape(hists):
    shape = {"model": "template", "hists": hists}
    if len(hists) > 1:
        shape["combine"] = "sum"
    return shape


def component_shape(bm, comp, process, region, functions=False, rmc_power="off", rmc_endpoint="off"):
    """The shape treatment of one process as config keys ({"shape": {...}, "variations": [...]}), following build_model.py
    (`_component_shape`, FIT_PDF_TYPE auto): None for a plain template of `trk_<set>/obs`."""
    sel = region.selection
    binned = not functions
    key = f"trk_{sel}/obs"
    shape_sets = bm.env_sets("SHAPE_SETS", comp)
    shape_range, explicit = bm.shape_fit_range(process, region, comp)
    hists = [f"trk_{s}/obs" for s in shape_sets] if shape_sets else None
    if shape_range is not None and shape_range[0] < region.xmin and not shape_sets and region.base in bm.UNCUT_SHAPE_SETS:
        shape_sets = [bm.UNCUT_SHAPE_SETS[region.base] + (sel - region.base)]
        hists = [f"trk_{s}/obs" for s in shape_sets]
    out = {}
    if comp == "cosmic":
        control = bm.env_sets("CONTROL_SETS", comp) or ([] if region.crv_inverted else [sel + bm.CRV_INVERTED])
        hists = (hists or [key]) + [f"trk_{s}/obs" for s in control]
        if control:    # no simulated cosmic passes the veto: the rate comes from the CRV-tagged region (as build_model.py)
            out["rate_fallback"] = {"hists": [f"trk_{s}/obs" for s in control],
                                    "divide_by": bm.COSMIC_CR_RATIO[region.negative_tracks]}
    spectrum = [n for n, treatment in (("RMCPower", rmc_power), ("RMCEndpoint", rmc_endpoint)) if treatment != "off"]
    if spectrum and comp in bm.RMC_POWER_SAMPLES[process]:
        sets = shape_sets or [sel]
        out["variations"] = [{"name": n, "systematic": n, "sets": sets, "mode": "shape_only"} for n in spectrum]
    shape = {}
    if comp == "signal":
        if not functions:
            return dict(out, **({"shape": _hist_shape(hists)} if hists else {})) or None
        shape = {"model": "fit", "function": "dscb", "binned": False,
                 "fit_range": list(shape_range or (region.xmin, min(region.xmax, bm.SIGNAL_FIT_MAX[process])))}
    elif comp == "dio":
        if bm.env_setting("TAIL_MODEL", comp, "convolution").lower() == "convolution" and region.xmax > bm.DIO_TAIL_START:
            # the tail above DIO_TAIL_START is the generated spectrum (set 10) convolved with the momentum response
            out["tail"] = {"start": float(bm.DIO_TAIL_START), "truth": "trk_10/MC_GenE", "response": "trk_10/dP",
                           "rel_error": DIO_TAIL_REL_ERROR}
        return dict(out, **({"shape": _hist_shape(hists)} if hists else {})) or None
    else:
        function = bm.analytic_pdf(process, comp, region, None, f"{comp}_shape", shape_range[0] if shape_range else None)
        if function is None:
            return out or None
        name, order, params = (*function, None) if len(function) == 2 else function
        shape = {"model": "fit", "function": name, "order": order, "binned": binned}
        if params:
            shape["params"] = {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()}
        if shape_range is not None:
            shape["fit_range"] = list(shape_range)
            if not explicit:
                shape["fit_range_note"] = "default"
        if not comp.startswith("rmc"):
            shape["sparse_fallback"] = {"min_filled_fraction": bm.SPARSE_FRACTION, "model": "uniform"}
    if hists:
        shape["hists"] = hists
        if len(hists) > 1:
            shape["combine"] = "sum"     # as build_model.py: the histograms are added
    return dict(out, shape=shape)


def _round(x):
    return float(x)


def sample_entry(name, info, exposure, mode):
    """The config sample of one dataset: files and the explicit normalization (build_model.py/samples.py weights)."""
    fname = f"ConvAna.cnv_ana.{info.dataset}.m{mode}.root"
    entry = {"name": name, "title": None, "files": [fname], "files_mode": "pooled"}
    if info.per_livetime:
        entry["normalization"] = {"method": "livetime", "exposure": _round(exposure.livetime),
                                  "generated_livetime": _round(info.ngen), "events": int(info.nevents)}
    else:
        rate = info.rate * (exposure.reference if info.kind == "signal" else 1.)
        entry["normalization"] = {"method": "ngen", "npot": _round(exposure.npot), "rate": float(rate),
                                  "ngen": _round(info.ngen), "events": int(info.nevents)}
    return entry


def envelope_block(bm, process):
    """The explicit `envelope` block of build_model.py's `mc.Envelope(absorbs="*")`: every setting of the mu2ecombine defaults
    written out (read from a default Envelope, so the block is what build_model.py builds)."""
    e = bm.mc.Envelope(absorbs="*")
    return {"families": {fam: list(orders) for fam, orders in e.families.items()}, "absorbs": "*",
            "chisq_p_min": e.chisq_p_min, "ftest_p_max": e.ftest_p_max, "enforce_ftest": e.enforce_ftest,
            "keep_all": e.keep_all, "penalty": e.penalty, "starts": e.starts, "title": bm.title(process, "env")}


def data_sample_entries(samples):
    """The MDS ensembles of samples.py (`--data mds3c|mds3d`) as config samples: unweighted data histograms (weight 1)."""
    return [{"name": name, "title": f"Data ({name[5:]})", "files": [f"ConvAna.cnv_ana.{dataset}.m1.root"],
             "files_mode": "pooled", "data": True, "normalization": {"method": "weight", "weight": 1.}}
            for name, (dataset, nevents) in samples.DATA.items()]


def export(analysis_dir, process, selections, rmc_free=False, exposure_name="run1a", two_bb=False, reference=None,
           name=None, hist_dir=HIST_DIR, functions=False, rmc_power="auto", rmc_endpoint="off", envelope=False,
           data_samples=False, counting=True, control_regions=(), charge_inverted_range=None):
    """The config (a dict) of the model `build_model.py -p <process> -s "<selections>" [--rmc-free] [--envelope]` builds.
    envelope: the background envelope of every non-control channel (and `lumi` does not apply to it); data_samples: the MDS
    data ensembles as samples (data source `sample`). counting: the `counting` block of build_model.py's cut-and-count model
    (optimized window; with a floating RMC rate the counting model has no control region and keeps the rmcN prior).
    control_regions: offsets (sums of 1000/2000/4000) of control channels added to every selection, as build_model.py -c;
    charge_inverted_range: their momentum range when charge-inverted (build_model.py --charge-inverted-range). A
    charge-inverted region floats the RMC rate (rmcNorm) and, with rmc_power "auto", the RMC spectrum power; models with
    control regions have no counting block."""
    samples, bm = load_analysis(analysis_dir)
    exposure = samples.Exposure(exposure_name, two_bb)
    if reference:
        exposure.reference = reference
    infos = samples.dataset_info(exposure)
    mode = exposure.hist_mode
    control_regions = [int(o) for o in control_regions]
    for o in control_regions:
        if o % 1000 or not 1 <= o // 1000 <= 7:
            sys.exit(f"export_config.py: control region offset {o} is not a sum of the flags 1000, 2000 and 4000")
    flags = [x // 1000 for x in list(selections) + control_regions]
    rmc_control = any(f & (bm.CHARGE_INVERTED // 1000) for f in flags)
    rmc_free = rmc_free or rmc_control               # build_model.py: a charge-inverted region floats the RMC rate
    if rmc_power == "auto":
        rmc_power = "free" if rmc_control else "off"
    if control_regions:
        counting = False
    name = name or "_".join([process] + [str(s) for s in selections] + [f"cr{o}" for o in control_regions]
                            + (["rmcfree"] if rmc_free and not rmc_control else []) + (["env"] if envelope else []))

    sample_cfg, channels, present = {}, [], []
    regions = []
    for s in selections:
        for sel in [s] + [s + o for o in control_regions]:
            region = bm.Region(process, sel)
            if charge_inverted_range and region.charge_inverted:
                region.xmin, region.xmax = charge_inverted_range
            regions.append(region)
    for region in regions:
        sel = region.selection
        comps = (["signal"] if region.has_signal else []) + bm.background_components(process, region)
        procs = []
        for comp in comps:
            info = infos[process if comp == "signal" else comp]
            s = sample_cfg.setdefault(comp, sample_entry(comp, info, exposure, mode))
            s["title"] = bm.title(process, comp)
            s["color"] = COLORS[comp]
            if comp == "signal":
                s["signal"] = True
            entry = {"sample": comp}
            entry.update(component_shape(bm, comp, process, region, functions, rmc_power, rmc_endpoint) or {})
            procs.append(entry)
            present.append(comp)
        ch = {"name": bm.channel_name(region), "hist": f"trk_{sel}/obs",
              "observable": {"name": f"obs_{region.selection}", "lo": region.xmin, "hi": region.xmax,
                             "bin_width": bm.BIN_WIDTH, "title": "Momentum (MeV/c)"},
              "processes": procs}
        if region.has_signal:
            ch["blind"] = list(bm.BLIND[process])
        if envelope and not region.is_control:
            ch["data"] = {"source": "asimov"}
            ch["envelope"] = envelope_block(bm, process)
        channels.append(ch)

    # the rate uncertainties of the analysis, as it declares them (only those that act on a process of the model)
    rec = Recorder()
    samples.rate_uncertainties(rec, rmc_floating=rmc_free, data_driven=["env"] if envelope else [])
    lnN = [x for x in rec.lnN_ if any(_applies(p, x["processes"]) for p in present)]
    for x in lnN:
        if x["group"] is None:
            del x["group"]
    rate_params = [dict(r, frozen=False) for r in rec.rate_params if any(_applies(p, r["processes"]) for p in present)]

    cfg = {
        "schema": SCHEMA, "name": name,
        "description": f"Run 1A {process} model, selection set(s) {' '.join(map(str, selections))}"
                       f"{', floating RMC rate (rmcNorm)' if rmc_free else ''}{', with the background envelope (discrete profiling) absorbing the backgrounds' if envelope else ''}; the shapes of build_model.py (with the DIO tail replacement where the window reaches it). Written by "
                       "export_config.py from the analysis' samples.py and build_model.py: edit the numbers or regenerate.",
        "hist_dir": hist_dir,
        "workspace": True,
        "poi": {"range": POI_RANGE, "reference": {"value": exposure.reference, "label": "R_mue = BR(signal) / BR(capture)"}},
        "figure_label": list(bm.figure_label(exposure)),
        "card_comments": [f"N(POT): {exposure.npot:.3e}", f"Livetime: {exposure.livetime:.3e}",
                          f"N(muons): {exposure.nmuons:.3e}"],
        "samples": list(sample_cfg.values()) + (data_sample_entries(samples) if data_samples else []),
        "channels": channels,
        "rate_params": rate_params,
        "scale_params": {"processes": "*", "range": [0., 100.], "frozen": True},
        "groups": {"mcstat": "mcstat_*"},
        "uncertainties": {"lnN": lnN, "mc_stats": False},
    }
    if counting:
        cfg["counting"] = {"window": "optimize"}
        if rmc_free:
            # build_model.py: a single bin cannot constrain a free RMC rate, so the counting model keeps the rmcN prior
            rec_cc = Recorder()
            samples.rate_uncertainties(rec_cc, rmc_floating=False, data_driven=["env"] if envelope else [])
            lnN_cc = [x for x in rec_cc.lnN_ if any(_applies(p, x["processes"]) for p in present)]
            for x in lnN_cc:
                if x["group"] is None:
                    del x["group"]
            cfg["counting"]["drop_rate_params"] = [r["name"] for r in rate_params]
            cfg["counting"]["lnN"] = [x for x in lnN_cc if x not in lnN]
    if "free" in (rmc_power, rmc_endpoint):
        cfg["uncertainties"]["unconstrained"] = [n for n, m in (("RMCPower", rmc_power), ("RMCEndpoint", rmc_endpoint))
                                                 if m == "free"]
    return cfg


def _applies(process, patterns):
    """Does the (possibly negated) pattern list select `process`, as mu2ecombine's lnN selection does."""
    pats = [patterns] if isinstance(patterns, str) else patterns
    pos = [p for p in pats if not p.startswith("!")]
    neg = [p[1:] for p in pats if p.startswith("!")]
    return (not pos or any(fnmatch.fnmatchcase(process, p) for p in pos)) and not any(fnmatch.fnmatchcase(process, p) for p in neg)


def write(cfg, path):
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
        f.write("\n")
    print(f"wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--analysis-dir", help="directory with the analysis' samples.py and build_model.py (default: $MUMEP_ANA_COMBINE_DIR)")
    p.add_argument("-p", "--process", choices=("mumem", "mumep"), default="mumem")
    p.add_argument("-s", "--selections", default="20", help="selection sets, space separated (one channel each)")
    p.add_argument("--rmc-free", action="store_true", help="floating RMC rate (rmcNorm) instead of the rmcN uncertainty")
    p.add_argument("--envelope", action="store_true", help="a background envelope in every non-control channel (build_model.py --envelope)")
    p.add_argument("--data-samples", action="store_true", help="add the MDS data ensembles (data_mds3c, data_mds3d) as samples")
    p.add_argument("--functions", action="store_true", help="unbinned fits and a DSCB signal (build_model.py --functions)")
    p.add_argument("-c", "--control-regions", default="",
                   help="control region offsets added to each set, space separated (build_model.py -c; e.g. 4000 for the "
                        "charge-inverted RMC control region)")
    p.add_argument("--charge-inverted-range", type=float, nargs=2, metavar=("LO", "HI"),
                   help="momentum range of the charge-inverted channels (build_model.py default: mumem 95-105, mumep 87-97)")
    p.add_argument("--rmc-power", choices=("auto", "off", "constrained", "free"), default="auto",
                   help="RMCPower spectrum variations of the 0n RMC and their prior (auto, as build_model.py: free with a "
                        "charge-inverted region, otherwise off)")
    p.add_argument("--rmc-endpoint", choices=("off", "constrained", "free"), default="off")
    p.add_argument("--no-counting", action="store_true", help="no `counting` block (build_model.py --no-cc)")
    p.add_argument("--exposure", default="run1a", choices=("run1a", "run2"))
    p.add_argument("--2bb", dest="two_bb", action="store_true", help="the 2BB duty cycle and POT rate and the .m2 inputs")
    p.add_argument("--reference", type=float, help="branching fraction at r = 1 (default: the analysis')")
    p.add_argument("--name", help="model name (default: <process>_<sets>[_rmcfree])")
    p.add_argument("--hist-dir", default=HIST_DIR, help=f"hist_dir of the config (default {HIST_DIR})")
    p.add_argument("--all", action="store_true", help="write the example models (mumem_75, mumep_40, mumep_40_rmcfree, mumep_40_env, mumem_75_cr4000, mumep_40_cr4000) to -o <dir>")
    p.add_argument("-o", "--output", required=True, help="output file (a directory with --all)")
    args = p.parse_args(argv)
    common = dict(exposure_name=args.exposure, two_bb=args.two_bb, reference=args.reference, hist_dir=args.hist_dir,
                  functions=args.functions, rmc_power=args.rmc_power, rmc_endpoint=args.rmc_endpoint,
                  counting=not args.no_counting)
    if args.all:
        os.makedirs(args.output, exist_ok=True)
        for name, kw in EXAMPLES:
            write(export(args.analysis_dir, name=name, **{**common, **kw}), os.path.join(args.output, f"{name}.json"))
        return 0
    write(export(args.analysis_dir, args.process, [int(s) for s in args.selections.split()], args.rmc_free, name=args.name,
                 control_regions=args.control_regions.split(), charge_inverted_range=args.charge_inverted_range,
                 envelope=args.envelope, data_samples=args.data_samples or args.envelope, **common), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
