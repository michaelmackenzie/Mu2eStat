# Mu2eStat

The statistics layer for Mu2e analyses: build [Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) models
from histograms and RooFit PDFs, and run the standard studies on them (limits, significance, exposure and fit-range scans,
bias tests, envelope scans) from Python, a command line, or (later) an MCP server.

| Package | What |
|---|---|
| `mu2ecombine` | Builds a Combine model (datacards, shapes, workspaces) from ROOT objects in a short Python script. [docs/mu2ecombine.md](docs/mu2ecombine.md), design notes in [docs/mu2ecombine_design.md](docs/mu2ecombine_design.md). |
| `mu2estat` | Runs Combine on a model and returns parsed results: runner, parsers, generic studies, task registry, CLI. |

## Environment rule

**Ntuple processing runs in muse or pyenv. Combine and Mu2eStat run in the Combine (conda) environment.** The two sides exchange
ROOT files (histograms) and JSON (results) only: Combine needs its own ROOT, which cannot share a process with the muse
or pyenv ROOT. Set up the Combine environment once as described in [env/README.md](env/README.md), then:

```bash
export PATH=<env prefix>/bin:$PATH
export PYTHONPATH=<this repository>:$PYTHONPATH      # or pip install -e .
python -m mu2estat env                               # checks Combine, the library and ROOT
```

## Quick start

A *model builder* is a Python file with `build(outdir, **params) -> model directory` that writes a model with `mu2ecombine`.
`examples/toy_builder.py` is a generic one (toy signal and background histograms generated in the script).

```bash
python -m mu2estat list                                           # the tasks
python -m mu2estat describe limits                                # parameters, defaults, metrics
python -m mu2estat build --builder examples/toy_builder.py --param signal_scale=2 --out out/model
python -m mu2estat run limits --model out/model --out out/limits --json out/limits.json
python -m mu2estat run significance --model out/model --param signal_strength=5 --json out/sig.json
python -m mu2estat run livetime_scan --builder examples/toy_builder.py --param scales=0.5,1,2 --out out/lt
```

From Python:

```python
from mu2estat import builders
from mu2estat.tasks import run_task
model = builders.build_model("examples/toy_builder.py", "out/model", {"signal_scale": 2})
res = run_task("limits", model, "out/limits", {"cl": 0.95})
print(res["metadata"]["limit_exp_0"])
```

Task parameters from the command line are strings, coerced to the types in the task spec; builder parameters are coerced to
the types of the builder's defaults. `--model` accepts a model directory (with `combined.txt`), a datacard or a workspace.

## Tasks

| Task | What | Main metrics (`metadata`) |
|---|---|---|
| `limits` | Asimov / blind / observed upper limits, CL configurable (default 0.90) | `limit_obs`, `limit_exp_m2`, `limit_exp_m1`, `limit_exp_0`, `limit_exp_p1`, `limit_exp_p2` |
| `significance` | Expected discovery significance for a signal strength (Asimov), or observed | `significance_exp`, `pvalue_exp` |
| `livetime_scan` | Expected limit vs. exposure scale, through the frozen `yieldScale` rate parameter | `scales`, `limits_exp_0`, `limit_exp_*` at scale 1 |
| `fit_range_scan` | Expected limit vs. fit range, by narrowing the written model | `best_low`, `best_high`, `limit_exp_0_best`, `points` |
| `bias_test` | Toys from one model fit with the same or another; pulls | `pull_mean`, `pull_width`, `r_bias`, `n_good` |
| `envelope_scan` | r scans per envelope function and profiled index (discrete profiling) | `n_functions`, `envelope_max_deviation` |
| `nuisance_comparison` | Limit with all nuisances profiled vs. frozen | `limit_exp_0_full`, `limit_exp_0_frozen`, `systematic_degradation` |

The exposure scan needs the model to declare `model.rate_param("yieldScale", processes="*")`. Each scan point sets and freezes
it (floating, it is degenerate with the signal strength); the same freezing applies in every task.

## Result contract

Every task returns (and `--json` writes) the same structure as the analysis-mcp analyses:

```json
{"status": "success", "files": ["..."], "message": "90% CL limit on r: expected 1.27, Asimov 1.276",
 "metadata": {"limit_exp_0": 1.27, "limit_exp_m1": 0.77, "limit_obs": 1.276, "cl": 0.9}}
```

`status` is `success` or `error`; metrics are flat in `metadata`; `files` lists the outputs (Combine files, logs, figures,
`result.json`). Tasks never raise: failures come back as `status: error` with the reason in `message`. The command line exits 0 on
success and 1 otherwise. Combine runs as logged subprocesses (`<workdir>/logs`), one thread each.

## Tests

```bash
python -m unittest discover -s tests         # about 3.5 minutes; set MU2ESTAT_TEST_DIR to keep the outputs
```

See [AGENTS.md](AGENTS.md) for the layout and conventions, and [docs/HISTORY.md](docs/HISTORY.md) for where `mu2ecombine` came from.
