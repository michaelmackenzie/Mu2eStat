# Mu2eStat

The statistics layer for Mu2e analyses: build [Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) models
from histograms and RooFit PDFs, and run the standard studies on them (limits, significance, exposure and fit-range scans,
bias tests, envelope scans) from Python, a command line, or an MCP server.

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

`mu2ecombine.mu2e_physics` (used by analysis builders, not by the toy ones) reads the constants of Mu2eEvtAna's
`plotter/physics/Mu2ePhysics.C`, so such builders need a Mu2eEvtAna clone **next to this repository** (a sibling directory
named `Mu2eEvtAna`), or `MU2EEVTANA_DIR` (a clone) or `MU2E_PHYSICS_HEADER` (the file itself) set. The first file that exists
wins, in this order (`mu2ecombine.physics.header_candidates()` lists them; the error message names them all):

1. `$MU2E_PHYSICS_HEADER`
2. `$MU2EEVTANA_DIR/plotter/physics/Mu2ePhysics.C`
3. `<parent of this repository>/plotter/physics/Mu2ePhysics.C` (the layout from when this package lived inside Mu2eEvtAna)
4. `<parent of this repository>/Mu2eEvtAna/plotter/physics/Mu2ePhysics.C` (a sibling clone)

The toy builder and the tasks do not need it. How samples are normalized from the Norm tree of an ntuple
(`Sample.from_ngen`, `Sample.from_livetime`) is described in [docs/mu2ecombine.md](docs/mu2ecombine.md).

**Using a release?** `source <releases>/setup_mu2estat.sh [version]` replaces the two `export` lines, and
[docs/workflow.md](docs/workflow.md) walks through the whole chain: new dataset, histograms (Mu2eEvtAna), model, limits.

## Quick start

A *model builder* is a Python file with `build(outdir, **params) -> model directory` that writes a model with `mu2ecombine`.
`examples/toy_builder.py` is a generic one (toy signal and background histograms generated in the script).
For Mu2eEvtAna histograms, `--builder mu2estat.config_builder` builds the model from a JSON config with no
builder code: [docs/config_builder.md](docs/config_builder.md). `python -m mu2estat describe-config cfg.json` lists
the override knobs of a config and `python -m mu2estat validate-config cfg.json k=v ...` checks it (exit 1 on problems;
`--json PATH` for either; no ROOT needed).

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

Extra Combine command-line arguments (for example `--noFitAsimov`, `--rAbsAcc 0.001 --rRelAcc 0.001`,
`--freezeParameters a,b`) can be given to every task, in three equivalent forms:

```bash
python -m mu2estat run limits --model out/model --combine-args '--noFitAsimov --rAbsAcc 0.001 --rRelAcc 0.001'   # CLI, repeatable
run_task("limits", model, "out/limits", {"extra_args": "--noFitAsimov"})      # Python; "combine_args" is accepted as an alias
# statkit / MCP params: {"task": "limits", "combine_args": "--noFitAsimov --rAbsAcc 0.001"}
```

The string is split with shell quoting rules and applied to the task's own options (which are unchanged): Combine rejects most
options given twice, so a user option replaces the task's own occurrence of it (e.g. `--rAbsAcc`, `--cminDefaultMinimizerStrategy`)
and goes last; `--freezeParameters` and `--setParameters` are merged with the task's list (the model's own frozen parameters stay
frozen) and `--X-rtd` is added; any other option is appended. Several `--combine-args` are joined in order. `bias_test` applies
them to both the generation and the fit (after `gen_args`/`fit_args`). The final command line is the first line of each Combine
log (`<workdir>/logs`), and the arguments are recorded as `extra_args` in `result.json` and the result `metadata`.

Task parameters from the command line are strings, coerced to the types in the task spec; builder parameters are coerced to
the types of the builder's defaults. `--model` accepts a model directory (with `combined.txt`), a datacard or a workspace.

## Tasks

| Task | What | Main metrics (`metadata`) |
|---|---|---|
| `limits` | Asimov / blind / observed upper limits, CL configurable (default 0.90); `mask_channels` leaves channels out of the fit | `limit_obs`, `limit_exp_m2`, `limit_exp_m1`, `limit_exp_0`, `limit_exp_p1`, `limit_exp_p2` |
| `significance` | Expected discovery significance for a signal strength (Asimov), or observed (`data=observed`); `method=hybridnew`: p-value from toys | `significance_exp`, `pvalue_exp` (Asimov); `significance_obs`, `pvalue_obs` (observed) |
| `livetime_scan` | Expected limit vs. exposure scale, through the frozen `yieldScale` rate parameter | `scales`, `limits_exp_0`, `limit_exp_*` at scale 1 |
| `fit_range_scan` | Expected limit vs. fit range, by narrowing the written model | `best_low`, `best_high`, `limit_exp_0_best`, `points` |
| `bias_test` | Toys from one model fit with the same or another; pulls; mumep_ana's `plot_combine_fits.C` figure ([docs/stat_methods.md](docs/stat_methods.md)) | `pull_mean`, `pull_width`, `pull_fit_mean`, `pull_fit_width`, `r_median`, `r_bias`, `n_good` |
| `bias_scan` | `bias_test` at several injected signal strengths (`jobs` in parallel): pull mean/width and r bias vs injected r | `max_abs_pull_mean`, `max_pull_width_dev`, `max_abs_r_bias`, `points` |
| `cut_and_count` | Counting-model limits (all uncertainties, statistics only), Asimov significance, optional toy limit and shape-model comparison; from a `cc/` model or from `yields` | `limit_exp_0`, `limit_exp_0_stat_only`, `significance_exp`, `systematic_degradation`, `limit_hybrid` |
| `hybrid_limits` | Toy-based CLs limit (Combine HybridNew): adaptive search or a merged grid with expected bands; `jobs` cores | `limit_obs`, `limit_obs_err`, `limit_exp_*` (grid), `asymptotic_limit_exp_0` |
| `envelope_scan` | r scans per envelope function and profiled index (discrete profiling) | `n_functions`, `envelope_max_deviation` |
| `fit_diagnostics` | Signal+background FitDiagnostics fit (Asimov at `signal_strength` or observed); pre-/post-fit stacks and nuisance pull figures | `r_fit`, `r_err_lo`, `r_err_hi`, `fit_status`, `n_nuisances` |
| `compare_models` | Compare two written models (this and `other`): cards, rates, fits, shapes bin by bin, workspace parameters | `identical`, `n_rate_diffs`, `max_shape_rel_diff`, `max_param_rel_diff` |
| `parameter_scan` | Profile-likelihood scan of one parameter (MultiDimFit grid), channels can be masked (`mask_channels`): best fit, 68/95% intervals, figure | `best`, `lo68`, `hi68`, `lo95`, `hi95` |
| `selection_test` | Extra cut on a Mu2eEvtAna selection set, re-filled from the per-event trees (`model` is a config JSON, [docs/selection_test.md](docs/selection_test.md)): re-fills the sample files (`keep`: minimal output files by default, `all` for full copies; `keep_sets` for extra directories), builds the model of the new set, runs `limits` | `limit_exp_0` (and the other `limits` metrics), `eff_<sample>_<set>`, `yield_<channel>_<process>` |
| `optimize_selection` | Cut optimization on the per-event trees of the config's samples (`model` is a config JSON, [docs/optimize.md](docs/optimize.md)): greedy / multi-start / refined search of S/sqrt(B) (or Asimov Z, Punzi, 1/expected UL) with an even/odd train/test split, array veto windows; writes `candidates.json` and a `mu2eevtana.selections/1` file; `check_top_n` runs `selection_test` on the best candidates in one refill pass, `jobs` limits at a time | `fom_train`, `fom_test`, `fom_full`, `s`, `b`, `eff`, `n_candidates` (`limit_exp_0`, `limit_exp_0_c<rank>` with `check_top_n`) |
| `nuisance_comparison` | Limit with all nuisances profiled vs. frozen | `limit_exp_0_full`, `limit_exp_0_frozen`, `systematic_degradation` |

Models with several POIs: `limits`, `significance`, `hybrid_limits`, `cut_and_count` and the bias tasks take `poi` and `other_pois` (and `limits` `all_pois`); see [docs/stat_methods.md](docs/stat_methods.md).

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

## MCP server

`python -m mu2estat.mcp` (or `python -m mu2estat serve`) starts an MCP server in the Combine environment (needs `fastmcp`).
Transports: stdio (default) and streamable HTTP (`--transport http --host 127.0.0.1 --port 8000`, endpoint `/mcp`).

| Tool | What |
|---|---|
| `environment()` | Combine path, versions, backend, work root |
| `list_tasks()` / `describe_task(name)` | the registry: descriptions, metrics, full parameter schema |
| `build_model(builder, params, out_dir)` | run a builder (a `.py` file or an importable module name such as `mu2estat.config_builder`; `params` may hold the dotted override keys, `{"config": "cfg.json", "scale.cosmics": 1.2}`); result has `model_dir` in `metadata` |
| `run_task(task, model or card, params, out_dir, builder=None, build_params=None)` | run a task; `builder` as above, `build_params` as the `params` above; result contract |
| `describe_model(model_dir)` | compact summary from `model.json` (or the datacard): POIs, channels, processes with yields, nuisances |
| `describe_config(config)` | for a `config_builder` JSON file: samples, channels, uncertainties and the valid override **knobs** (key, type, current value); no ROOT |
| `fit_process(config, channel, process, overrides, reference, out_dir)` | build ONE process of a config alone (shape fit or template, figures) to debug a shape choice; no model is written |
| `compare_models(a, b)` | the `compare_models` task on two model directories: cards, rates, fits, shapes bin by bin, workspace parameters |
| `validate_config(config, overrides)` | schema + flat overrides check before any run: `{ok, problems, message}`, problems name the key paths; no ROOT |

Builds and tasks run as subprocesses of the command line (`python -m mu2estat build|run ... --json`) with a `timeout`
parameter in seconds (default 1800 for tasks, 600 for builds); a ROOT crash or timeout comes back as `status: error`
and cannot take the server down. Concurrent runs share a core budget, `$MU2ESTAT_MAX_CORES` (default 8): each run reserves its `jobs` parameter (else 1) and waits while the budget is used up. Output directories default under `$MU2ESTAT_WORK_ROOT` (else `$TMPDIR/mu2estat`, else
`/tmp/$USER/mu2estat`); an existing non-empty `out_dir` is refused unless `overwrite=true`. Paths are on the server's host.

Claude Code client configuration (stdio; the server must run in the Combine environment):

```bash
claude mcp add mu2estat -e PYTHONPATH=<clone> -- <prefix>/bin/python -m mu2estat.mcp
```

or in `.mcp.json`:

```json
{"mcpServers": {"mu2estat": {"command": "<prefix>/bin/python", "args": ["-m", "mu2estat.mcp"],
                              "env": {"PYTHONPATH": "<clone>", "MU2ESTAT_WORK_ROOT": "<scratch dir>"}}}}
```

(`PYTHONPATH` is not needed if the package is installed with `pip install -e <clone>`.) For a shared HTTP server, start it
with `--transport http` and point the client at `http://<host>:<port>/mcp`.

## Mu2eBO kit (statkit)

The same server is a Mu2eBO *native contract kit*: next to the interactive tools it always offers `submit`, `status`,
`results`, `check`, `describe` and `cancel` (Mu2eBO's evaluator contract), so a Mu2eBO study can run Combine tasks as steps
with one `[statkit]` entry in Mu2eBO's `kits.toml` and no adapter code. (The tools are always on: they are inert unless
called, and a second start flag would only be one more thing to forget.)

- **submit(name, params, files, inputs)**: starts `python -m mu2estat run <task> --builder ...` in the background, in its own
  process group, inside the server's core budget (`MU2ESTAT_MAX_CORES`). The handle is `name`; resubmitting the same name
  with the same arguments returns the same handle (different arguments are refused).
  `params` is flat: `builder` (model builder file, required), `task` (default `limits`), `input_param` (builder parameter
  that gets the input files, default `hist_files`), `build_params` (`"k=v;k=v"`), `timeout_s` (default 3600), and anything
  else: a task parameter if the task declares one of that name (`cl`, `expect_signal`, `jobs`, ...), otherwise a builder
  parameter (e.g. `window_lo`); `combine_args` (one string, shlex-split) adds Combine arguments to the task's Combine calls and is
  never sent to the builder. `files` + `inputs` (Mu2eBO FileRefs; `inputs` are the outputs of `files_from` steps) reach the
  builder comma-joined in `input_param`: `file://` as a local path, `root://` unchanged.
- **status(handle)**: `{state: working|completed|failed|cancelled, message, poll_ms, progress: null}`.
- **results(handle)**: `{metrics, files, metadata}`; `metrics` are the task's declared metrics (`list_tasks`) that the run
  produced as finite numbers (e.g. `limit_exp_0`), `files` are FileRefs (`file://` uris), `metadata` the task result's other fields.
- **check**: Combine environment, task known, builder file (or module) exists, parameters valid, input files visible; for
  `builder: mu2estat.config_builder` the config and every override key (also the dotted `scale.<sample>`, `lnN.<name>`, ...,
  which are routed to the builder) are validated first, so a bad key fails here with its key path, before a job exists.
  A config whose samples have `"input": <pattern>` takes its files from the step's `files`/`inputs`: `check` verifies that every
  such sample finds at least one input file and every input file a sample (docs/config_builder.md, "Inputs from a workflow
  step"); the kit sets the builder's `inputs_param` to `input_param`.
  **describe**: parameter and metric names; `describe(params={"builder": "mu2estat.config_builder", "config": "cfg.json"})`
  also returns `builder_knobs` (the config's flat override keys with type and current value). **cancel**: kills the job's process group.
- **State** is on disk under `$MU2ESTAT_KIT_STATE_DIR` (default `$MU2ESTAT_WORK_ROOT/kit`): `jobs/<handle>/job.json`, `job.log`,
  `out/`. Status, results and cancel work after a server restart (a job still queued for cores is relaunched).

Mu2eBO `kits.toml` entry (tokens resolve from the environment of the process that starts Mu2eBO; `MU2ESTAT_PREFIX` is the
Combine environment prefix, `MU2ESTAT_DIR` this clone):

```toml
[statkit]
command = ["${MU2ESTAT_PREFIX}/bin/python", "-m", "mu2estat.mcp"]
env_passthrough = []
set = { PYTHONPATH = "${MU2ESTAT_DIR}", PATH = "${MU2ESTAT_PREFIX}/bin:/usr/bin:/bin", MU2ESTAT_KIT_STATE_DIR = "${DATA_ROOT}/statkit", OPENBLAS_NUM_THREADS = "1", OMP_NUM_THREADS = "1" }
study_keys = { builder = "path" }
fixed_keys = { task = "string", build_params = "string", input_param = "string", timeout_s = "number", cl = "number", expect_signal = "number", jobs = "number" }
```

(plus the usual timing keys). In a study: `"kits": {"statkit": {"builder": "${ARTIFACT}/.../builder.py"}}`; a step with `"kit": "statkit"`,
`files_from: [<histogram steps>]`, `params: {"window_lo": "window_lo"}` (a knob to a numeric builder parameter) and
`fixed: {"task": "limits"}`. The objective names `<step>.limit_exp_0`. `significance_exp` is a metric of the `significance` task,
not of `limits`: a study that wants it adds a step with `fixed: {"task": "significance", "signal_strength": ...}` and names
`<step>.significance_exp` (the `limits` task does not run the significance fit). Tests: `tests/test_kit.py`; with
`MU2ESTAT_TEST_MU2EBO=<Mu2eBO checkout>` the replies are also run through Mu2eBO's `core/contract.py` parsers.

## Releases

A shared installation is one base Combine environment plus versioned code releases on top of it (a few MB each):
`source <releases>/setup_mu2estat.sh [vX.Y.Z | list]` sets up a version (default: `current`). Releases are made with
`env/make_release.sh --ref <tag> --env <base prefix> <releases>` and the base with `env/make_env.sh --lock --base <prefix>`;
see [env/PUBLISH.md](env/PUBLISH.md). (`make_env.sh` without `--base` still makes one full prefix per version.)

## Tests

```bash
python -m unittest discover -s tests         # about 3.5 minutes; set MU2ESTAT_TEST_DIR to keep the outputs
```

See [AGENTS.md](AGENTS.md) for the layout and conventions, and [docs/HISTORY.md](docs/HISTORY.md) for where `mu2ecombine` came from.
