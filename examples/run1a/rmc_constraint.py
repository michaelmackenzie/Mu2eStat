#!/usr/bin/env python
"""How well does the charge-inverted (e+) control region measure the RMC of the mu- --> e- search?

The same study as the analysis' rmc_constraint_study.py, from a control-region config (`mumem_75_cr4000.json`, from
`export_config.py -c 4000`) and mu2estat tasks only:

  free   model: RMCPower and RMCEndpoint with flat priors       (the config as written)
  prior  model: unit-Gaussian priors on both                    (overrides prior.RMCPower=constrained prior.RMCEndpoint=constrained)

and, on background-only Asimov data,
  * expected 90% CL limits (`limits`): signal region alone (CR channel masked), signal + control region, and with the
    spectrum frozen (prior model);
  * profile-likelihood scans (`parameter_scan`) of the control region alone (SR masked, r frozen): RMCPower with the rate
    floating and fixed, rmcNorm with the power floating and fixed, RMCEndpoint.

    python rmc_constraint.py --config mumem_75_cr4000.json --hist-dir <ConvAna histograms> --out <dir> [--jobs 4]

Run it in the Combine environment. It writes `<out>/summary.txt` and `<out>/summary.json`; each job's own files are in
`<out>/<model>/<job>/`. Not reproduced: the Fisher/`singles` fits, the 2D scans and the plots of the analysis study (they use
MultiDimFit options beyond these tasks); the scans here give the same grids.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from mu2estat import tasks
from mu2estat.cli import do_build

RANGES = "RMCPower=-5,5:RMCEndpoint=-5,0:rmcNorm=0.2,5:r=-20,20"     # the study's --setParameterRanges
LIMIT_ARGS = ["--setParameterRanges", RANGES]
MODELS = {"free": [], "prior": ["prior.RMCPower=constrained", "prior.RMCEndpoint=constrained"]}


def jobs_for(sr, cr):
    """(model, name, task, parameters): the study's jobs for the signal-region channel `sr` and control-region channel `cr`."""
    lim = {"extra_args": " ".join(LIMIT_ARGS)}
    cr_only = {"mask_channels": sr, "freeze": "r"}
    scan = lambda p, lo, hi, ranges, freeze="": ("parameter_scan", dict(cr_only, parameter=p, scan_min=lo, scan_max=hi, points=81,
                                                                       ranges=ranges, **({"freeze": "r," + freeze} if freeze else {})))
    out = [(m, "sr_limit", "limits", dict(lim, mask_channels=cr)) for m in MODELS]
    out += [(m, "sr_cr_limit", "limits", dict(lim)) for m in MODELS]
    out.append(("prior", "sr_cr_limit_frozen", "limits", dict(lim, freeze="RMCPower,RMCEndpoint")))
    for name, (task, par) in {
            "cr_scan": scan("RMCPower", -4, 4, "RMCEndpoint=-5,0:rmcNorm=0.2,5:r=-20,20"),
            "cr_scan_power_rate_fixed": scan("RMCPower", -4, 4, "RMCEndpoint=-5,0:r=-20,20", "rmcNorm"),
            "cr_scan_norm": scan("rmcNorm", 0.5, 1.5, "RMCPower=-4,4:RMCEndpoint=-5,0:r=-20,20"),
            "cr_scan_norm_power_fixed": scan("rmcNorm", 0.5, 1.5, "RMCEndpoint=-5,0:r=-20,20", "RMCPower"),
            "cr_scan_endpoint": scan("RMCEndpoint", -5, 0, "RMCPower=-5,5:rmcNorm=0.2,5:r=-20,20")}.items():
        out.append(("free", name, task, par))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="control-region config (mumem_75_cr4000.json)")
    p.add_argument("--hist-dir", help="histogram directory (default: the config's hist_dir)")
    p.add_argument("--out", required=True, help="output directory (must not exist)")
    p.add_argument("--signal-channel", default="set_75")
    p.add_argument("--control-channel", default="cr4000_75")
    p.add_argument("--jobs", type=int, default=4, help="Combine jobs in parallel, one core each (default 4)")
    args = p.parse_args(argv)
    if os.path.exists(args.out):
        sys.exit(f"rmc_constraint.py: {args.out} exists; give a new --out")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    dirs = {}
    for m, overrides in MODELS.items():
        params = [f"config={os.path.abspath(args.config)}", "plots=0", "counting=0"] + overrides
        if args.hist_dir:
            params.append(f"hist_dir={os.path.abspath(args.hist_dir)}")
        res = do_build("mu2estat.config_builder", params, os.path.join(args.out, m, "model"))
        if res["status"] != "success":
            sys.exit(f"rmc_constraint.py: building {m} failed: {res['message']}")
        dirs[m] = res["metadata"]["model_dir"]

    def run(job):
        m, name, task, params = job
        return job, tasks.run_task(task, dirs[m], os.path.join(args.out, m, name), params)

    with ThreadPoolExecutor(max_workers=max(1, min(args.jobs, 8))) as pool:
        done = list(pool.map(run, jobs_for(args.signal_channel, args.control_channel)))
    lines, summary = ["RMC constraint study (background-only Asimov data)", ""], {}
    for (m, name, task, _), res in done:
        md = res["metadata"]
        if res["status"] != "success":
            line = f"ERROR {res['message']}"
        elif task == "limits":
            line = (f"90% CL limit on r: expected {md['limit_exp_0']:.4g} (-1 sigma {md['limit_exp_m1']:.4g}, "
                    f"+1 sigma {md['limit_exp_p1']:.4g})")
        else:
            line = res["message"]
        lines.append(f"{m:6s} {name:26s} {line}")
        summary[f"{m}/{name}"] = {"status": res["status"], "message": res["message"], "metadata": md}
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
