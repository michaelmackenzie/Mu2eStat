# Run 1A mu- --> e- / e+ models as config-builder files

Explicit configs (schema `mu2estat.config_builder/2`, see `docs/config_builder.md`) of the three Run 1A analysis models.
Every number is written out (N(POT), rates per POT times the reference branching fraction, N(generated), events in the
datasets, the generated cosmic livetime, the rate uncertainties), so the models build and vary without the analysis code.

| file | model |
| --- | --- |
| `mumem_75.json` | mu- --> e-, selection set 75, DIO + cosmic + RPC + pbar + RMC, `rmcN` rate uncertainty |
| `mumep_40.json` | mu- --> e+, selection set 40, `rmcN` rate uncertainty |
| `mumep_40_rmcfree.json` | the same with a floating RMC rate `rmcNorm` instead of `rmcN` (and the RMC dropped from `lumi`) |

One file per flavour: the config has no variants. The processes are plain histogram templates (`trk_<set>/obs` of the
Mu2eEvtAna ConvAna files), i.e. the analysis' `FIT_PDF_TYPE=hist FIT_TAIL_MODEL=none` models. The fitted shapes, the DIO tail
and the cosmic shape from the CRV-tagged copy are not in the configs yet (`export_config.py: component_shape()` is where they
will be decided).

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
python examples/run1a/export_config.py --analysis-dir <mumep_ana>/analysis/combine -p mumep -s 40 --rmc-free \
    --hist-dir /path/to/hists -o mumep_40_rmcfree.json        # one model; $MUMEP_ANA_COMBINE_DIR replaces --analysis-dir
```

Run it in the Combine environment with `MU2EEVTANA_DIR` pointing to a Mu2eEvtAna clone (Mu2ePhysics.C). The checked-in files were
made from the analysis' current `samples.py` (`REDUCED_TRACKER = True`, MDC2025 r0103 inputs); regenerate after the analysis'
numbers change. Control regions (`-c`), the flat RMC sample, `--target` and the fits are not exported yet.

Validated against `build_model.py` (cards identical but the first comment line, workspace bins equal to 4e-16, limits equal) for
the template models with `FIT_PDF_TYPE=hist FIT_TAIL_MODEL=none FIT_CONTROL_SETS_COSMIC=<set>`: the last setting makes the
analysis' cosmic template use the channel's own histogram as the config does.
