# Run 1A mu- --> e- / e+ models as config-builder files

Explicit configs (schema `mu2estat.config_builder/2`, see `docs/config_builder.md`) of the three Run 1A analysis models.
Every number is written out (N(POT), rates per POT times the reference branching fraction, N(generated), events in the
datasets, the generated cosmic livetime, the rate uncertainties), so the models build and vary without the analysis code.

| file | model |
| --- | --- |
| `mumem_75.json` | mu- --> e-, selection set 75, DIO + cosmic + RPC + pbar + RMC, `rmcN` rate uncertainty |
| `mumep_40.json` | mu- --> e+, selection set 40, `rmcN` rate uncertainty |
| `mumep_40_rmcfree.json` | the same with a floating RMC rate `rmcNorm` instead of `rmcN` (and the RMC dropped from `lumi`) |
| `mumem_75_cr4000.json` | `mumem_75` plus the charge-inverted (e+) RMC control region `cr4000_75` (94-105 MeV/c, `build_model.py -c 4000 --charge-inverted-range 94 105 --rmc-endpoint free`): floating RMC rate `rmcNorm`, free `RMCPower`/`RMCEndpoint`, no counting block |
| `mumep_40_cr4000.json` | `mumep_40` plus its charge-inverted control region `cr4000_40` (`-c 4000`, 87-97 MeV/c) |
| `mumep_40_env.json` | `mumep_40` with the background envelope (`build_model.py --envelope`): the explicit `envelope` block (the mu2ecombine default families, `absorbs: "*"`, thresholds), Asimov data, `!env` on `lumi`, and the MDS data ensembles `data_mds3c` / `data_mds3d` as `"data": true` samples for `data=sample:data_mds3c` |

Every file also has the `counting` block of `build_model.py`'s cut-and-count model (written to `<out>/cc`; `--no-counting` leaves it out of an export, `counting=0` out of a build); the `rmcfree` flavour drops `rmcNorm` there and restores `lumi`/`rmcN`, as `build_model.py --rmc-free` does. The window is the S/sqrt(S+B) optimum (103.2-104.8 MeV/c for `mumem_75`, 90.6-92.2 for `mumep_40`).

One file per flavour: the config has no variants. Each process carries the analysis' own treatment, written out by
`export_config.py: component_shape()` from `build_model.py`'s per-process choices (`FIT_PDF_TYPE=auto`): DIO and signal are
templates; cosmic, RPC and pbar are binned Chebychev fits with the sparse-MC fallback to a uniform shape (fewer than 75% of the
bins filled); the RMC is an `endpoint` or `exp_poly` fit from 98 MeV/c (mu- --> e-) with a fit range beyond the window; the
cosmic shape is the sum of the selection's histogram and its CRV-tagged copy (`trk_<set+1000>/obs`, `combine: sum`) and the
rate falls back to the CRV-tagged yield / 754 (e-) or 471 (e+) when no simulated cosmic passes the veto. The DIO tail
(`FIT_TAIL_MODEL`) is not exported yet (`FIT_TAIL_MODEL=none` models); the exporter also takes `--functions` (unbinned fits,
DSCB signal) and `--rmc-power` / `--rmc-endpoint` `constrained|free` (RMC spectrum variations).

```bash
# in the Combine environment (see AGENTS.md); MU2EEVTANA_DIR is only needed by the exporter (Mu2ePhysics.C)
python -m mu2estat build --builder mu2estat.config_builder --out out/mumem_75 \
    --param config=examples/run1a/mumem_75.json --param hist_dir=/path/to/ConvAna/histograms
python -m mu2estat run limits --model out/mumem_75 --out out/mumem_75_limits
```

`hist_dir` is `$CONVANA_HIST_PATH` (expanded when the model is built); override it with `hist_dir=<directory>`. The inputs are
`ConvAna.cnv_ana.<dataset>.m1.root` for the datasets named in the `samples`. Useful overrides: `npot_scale=2` (exposure),
`ngen.<sample>`, `scale.<sample>`, `lnN.<name>`, `poi_hi`; `python -m mu2estat describe-config <file>` lists them all.

## Regenerating

`export_config.py` imports `samples.py` and `build_model.py` of the analysis (read only; no bytecode is written there), evaluates
the exposure, rates and per-process choices once and writes the config:

```bash
python examples/run1a/export_config.py --analysis-dir <mumep_ana>/analysis/combine --all -o examples/run1a
# the envelope flavour of one model: --envelope (also adds --data-samples)
python examples/run1a/export_config.py --analysis-dir <mumep_ana>/analysis/combine -p mumep -s 40 --rmc-free \
    --hist-dir /path/to/hists -o mumep_40_rmcfree.json        # one model; $MUMEP_ANA_COMBINE_DIR replaces --analysis-dir
```

Run it in the Combine environment with `MU2EEVTANA_DIR` pointing to a Mu2eEvtAna clone (Mu2ePhysics.C). The checked-in files were
made from the analysis' current `samples.py` (`REDUCED_TRACKER = True`, MDC2025 r0103 inputs); regenerate after the analysis'
numbers change. Control regions (`-c`, `--charge-inverted-range`) are exported (`mumem_75_cr4000`, `mumep_40_cr4000`); the flat RMC sample and `--target` are not.

Validated against `build_model.py` with its default settings but `FIT_TAIL_MODEL=none` (cards identical but the builder line,
workspace bins equal to 3e-13 except one tail bin of the mu- --> e+ `exp_poly` RMC fit, 3e-4, an ill-conditioned fit minimum,
fit parameters equal, limits equal). The overrides reproduce the analysis' switches: `fit_range_lo.set_75.rmc_ext=97` is
`FIT_SHAPE_RANGE_RMC_EXT=97,110`; `function.set_75.rmc_ext=exp_poly order.set_75.rmc_ext=2 params.set_75.rmc_ext="c1=-10,-100,100;c2=-5,-100,100"`
is `FIT_RMC_SHAPE=exp_poly2`; `prior.RMCPower=constrained` on the `--rmc-power free` config is `--rmc-power constrained`.

## The RMC constraint study

`rmc_constraint.py` is the analysis' `rmc_constraint_study.py` from `mumem_75_cr4000.json`: the free and prior models (the prior one by the
overrides `prior.RMCPower=constrained prior.RMCEndpoint=constrained`), expected limits for the signal region alone, signal + control
region and with the spectrum frozen (`limits`, `mask_channels`), and the control-region scans of RMCPower, rmcNorm and RMCEndpoint
(`parameter_scan`, `mask_channels=set_75 freeze=r`):

```bash
python examples/run1a/rmc_constraint.py --config examples/run1a/mumem_75_cr4000.json --hist-dir /path/to/hists --out out/rmc_study --jobs 4
```

Validated against the analysis' own Combine commands on a `build_model.py` copy of the same model: identical limits and
scan grids (the study's own AsymptoticLimits options differ from the task's, which moves the limit by up to 0.5% through the
bisection tolerance). The study's Fisher/`singles` fits, 2D scans and plots are not reproduced.
