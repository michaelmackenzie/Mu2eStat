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

Treatment so far: every process is a plain histogram template (`trk_<set>/obs`), as build_model.py does with
FIT_PDF_TYPE=hist FIT_TAIL_MODEL=none. Per-component shape models (fits, the DIO tail, the sparse fallback, RMC functions)
are added in `component_shape()`, the one place that decides them. One config per model flavour: there are no variants;
`--rmc-free` gives the flavour with a floating RMC rate (rmcNorm).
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
COLORS = {"signal": 600, "dio": 606, "cosmic": 856, "pbar": 613, "rpc_ext": 410, "rpc_int": 407, "rmc_ext": 625,
          "rmc_ext_0n": 625, "rmc_ext_1n": 627, "rmc_int": 623, "rmc_int_0n": 623, "rmc_int_1n": 624}
EXAMPLES = (("mumem_75", dict(process="mumem", selections=[75], rmc_free=False)),
            ("mumep_40", dict(process="mumep", selections=[40], rmc_free=False)),
            ("mumep_40_rmcfree", dict(process="mumep", selections=[40], rmc_free=True)))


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


def component_shape(comp, process, region, info):
    """The shape treatment of one process: None (a plain histogram template, `trk_<set>/obs`), or the config keys that
    go into the process entry. Templates only for now."""
    return None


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


def export(analysis_dir, process, selections, rmc_free=False, exposure_name="run1a", two_bb=False, reference=None,
           name=None, hist_dir=HIST_DIR):
    """The config (a dict) of the model `build_model.py -p <process> -s "<selections>" [--rmc-free]` builds."""
    samples, bm = load_analysis(analysis_dir)
    exposure = samples.Exposure(exposure_name, two_bb)
    if reference:
        exposure.reference = reference
    infos = samples.dataset_info(exposure)
    mode = exposure.hist_mode
    name = name or "_".join([process] + [str(s) for s in selections] + (["rmcfree"] if rmc_free else []))

    sample_cfg, channels, present = {}, [], []
    for sel in selections:
        region = bm.Region(process, sel)
        if region.is_control:
            sys.exit("export_config.py: control regions (selection flags 1000/2000/4000) are not exported yet")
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
            entry.update(component_shape(comp, process, region, info) or {})
            procs.append(entry)
            present.append(comp)
        ch = {"name": bm.channel_name(region), "hist": f"trk_{sel}/obs",
              "observable": {"name": f"obs_{region.selection}", "lo": region.xmin, "hi": region.xmax,
                             "bin_width": bm.BIN_WIDTH, "title": "Momentum (MeV/c)"},
              "processes": procs}
        if region.has_signal:
            ch["blind"] = list(bm.BLIND[process])
        channels.append(ch)

    # the rate uncertainties of the analysis, as it declares them (only those that act on a process of the model)
    rec = Recorder()
    samples.rate_uncertainties(rec, rmc_floating=rmc_free, data_driven=[])
    lnN = [x for x in rec.lnN_ if any(_applies(p, x["processes"]) for p in present)]
    for x in lnN:
        if x["group"] is None:
            del x["group"]
    rate_params = [dict(r, frozen=False) for r in rec.rate_params if any(_applies(p, r["processes"]) for p in present)]

    cfg = {
        "schema": SCHEMA, "name": name,
        "description": f"Run 1A {process} model, selection set(s) {' '.join(map(str, selections))}"
                       f"{', floating RMC rate (rmcNorm)' if rmc_free else ''}; every process a histogram template. Written by "
                       "export_config.py from the analysis' samples.py and build_model.py: edit the numbers or regenerate.",
        "hist_dir": hist_dir,
        "workspace": True,
        "poi": {"range": POI_RANGE, "reference": {"value": exposure.reference, "label": "R_mue = BR(signal) / BR(capture)"}},
        "figure_label": list(bm.figure_label(exposure)),
        "card_comments": [f"N(POT): {exposure.npot:.3e}", f"Livetime: {exposure.livetime:.3e}",
                          f"N(muons): {exposure.nmuons:.3e}"],
        "samples": list(sample_cfg.values()),
        "channels": channels,
        "rate_params": rate_params,
        "scale_params": {"processes": "*", "range": [0., 100.], "frozen": True},
        "groups": {"mcstat": "mcstat_*"},
        "uncertainties": {"lnN": lnN, "mc_stats": False},
    }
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
    p.add_argument("--exposure", default="run1a", choices=("run1a", "run2"))
    p.add_argument("--2bb", dest="two_bb", action="store_true", help="the 2BB duty cycle and POT rate and the .m2 inputs")
    p.add_argument("--reference", type=float, help="branching fraction at r = 1 (default: the analysis')")
    p.add_argument("--name", help="model name (default: <process>_<sets>[_rmcfree])")
    p.add_argument("--hist-dir", default=HIST_DIR, help=f"hist_dir of the config (default {HIST_DIR})")
    p.add_argument("--all", action="store_true", help="write the example models (mumem_75, mumep_40, mumep_40_rmcfree) to -o <dir>")
    p.add_argument("-o", "--output", required=True, help="output file (a directory with --all)")
    args = p.parse_args(argv)
    common = dict(exposure_name=args.exposure, two_bb=args.two_bb, reference=args.reference, hist_dir=args.hist_dir)
    if args.all:
        os.makedirs(args.output, exist_ok=True)
        for name, kw in EXAMPLES:
            write(export(args.analysis_dir, name=name, **kw, **common), os.path.join(args.output, f"{name}.json"))
        return 0
    write(export(args.analysis_dir, args.process, [int(s) for s in args.selections.split()], args.rmc_free, name=args.name,
                 **common), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
