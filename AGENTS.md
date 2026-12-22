# Mu2eStat: orientation for agents

Statistics layer for Mu2e Combine analyses. Read README.md first.

## Layout
- `mu2ecombine/`: model building (ROOT histograms and RooFit PDFs in, Combine datacards out). API is stable: `import mu2ecombine as mc`.
  Moved from Mu2eEvtAna/combine (see docs/HISTORY.md). ROOT objects are its public types.
- `mu2estat/env.py`: finds Combine, the library and ROOT; `environment_report()`; backend `local|apptainer`
  (`MU2ESTAT_COMBINE_BACKEND`).
- `mu2estat/runner.py`: `text2workspace`, `run_combine` -> `CombineResult`; parsers for the `limit` tree, MultiDimFit, FitDiagnostics, toys (uproot; PyROOT only for the fit-diagnostics nuisance table). Never raises.
- `mu2estat/builders.py`: load a builder file, coerce `k=v` params, `build_model`.
- `mu2estat/config_builder.py`: generic JSON-config builder (`--builder mu2estat.config_builder`); schema (`mu2estat.config_builder/2`, `/1` still accepted)/overrides in docs/config_builder.md, tests in `tests/test_config_builder.py`. `describe_config(cfg)` lists the valid override knobs and `validate_report` checks overrides (both ROOT-free; CLI `describe-config`/`validate-config`, MCP `describe_config`/`validate_config`, kit `check`/`describe`); tests in `tests/test_config_tools.py`. A new override family needs a knob entry in `describe_config` too. Samples may take `"input": <pattern>` instead of `files` (the kit's step inputs, matched on the basename; `resolve_inputs` is the single resolver, also used by the kit `check`); tests in `tests/test_config_inputs.py`. Schema /2 keys (explicit-number normalization, blind, groups, frozen/scale rate parameters, header lines): `tests/test_config_v2.py`. `examples/run1a/export_config.py` writes explicit /2 configs of the Run 1A mumem/mumep models from the analysis code. Cuts stay in Mu2eEvtAna; no default physics numbers.
- `mu2estat/compare.py`: `compare_models(a, b)` (cards, rates, fits, shapes, workspaces of two model directories); the `compare_models` task and CLI/MCP command wrap it. `config_builder.fit_process` builds one process alone (CLI `fit-process`, MCP `fit_process`). `studies/parameter_scan.py` (MultiDimFit grid of one parameter) and the `mask_channels` of `limits`/`parameter_scan` (Combine channel masks) serve the control-region models (`examples/run1a/rmc_constraint.py`). `mu2ecombine/counting.py`: `counting_model`, `window`, `window_kappas`; the config's `counting` block writes `<out>/cc`.
- `mu2estat/refill.py` + `studies/selection_test.py`: re-fill the `trk_<set>` histograms of Mu2eEvtAna files from the per-event `trs_<set>/tree` with an extra cut (RDataFrame/FillN, no Python event loops; hist<->branch table `TRACK_HIST_BRANCHES`), and the `selection_test` task (config JSON as `model`: refill into `<workdir>/hists`, remap the config's sets, build, `limits`). Docs: docs/selection_test.md; tests: `tests/test_refill.py`. Adding a re-fillable histogram = a table entry (check bin-identity with `compare_sets`).
- `mu2estat/studies/`: one module per study, each `study(model, workdir, **params) -> {status, files, message, metadata}` with `@study` (never raises, writes `result.json`). `_common.py` has the shared Combine options and model resolution.
- `mu2estat/tasks.py`: the task registry (`TaskSpec`/`ParamSpec`), the single source for the CLI and the MCP server. `run_task` validates parameters. `check_registry()` verifies specs against function signatures.
- `mu2estat/cli.py`: `python -m mu2estat {list,describe,env,build,run,describe-config,validate-config,fit-process,compare-models}`. `serve` starts the MCP server.
- `mu2estat/mcp_server.py` (`python -m mu2estat.mcp`): FastMCP server; tools `environment, list_tasks, describe_task, build_model, run_task, describe_model, describe_config, validate_config, fit_process, compare_models` are thin wrappers that run the CLI in a subprocess (`build_model`/`run_task` take a builder file or a dotted module name) (timeout, process-group kill, out_dir/overwrite policy, `MU2ESTAT_WORK_ROOT`). Parameter schemas come only from the registry. Tests: `tests/test_mcp_server.py` (in-process `fastmcp.Client`). Adding a task needs no server change.
- `mu2estat/kit.py`: the Mu2eBO contract tools (`submit, status, results, check, describe, cancel`, registered by `make_server`, always on). Jobs are background `mu2estat run` subprocesses with disk state under `$MU2ESTAT_KIT_STATE_DIR`; metrics = the task's declared metrics from the result metadata; params route to task params if the task declares them, else builder params. Tests: `tests/test_kit.py` (`MU2ESTAT_TEST_MU2EBO` adds Mu2eBO's contract parsers). Contract rules are in Mu2eBO `core/contract.py`: the handle must equal the submitted name; a declared metric missing from `results` fails the step.
- `examples/toy_builder.py`: generic builder used by tests and docs. `env/`: conda spec and lock file. `docs/`: design notes.

## Testing
In the Combine environment (`export PATH=<env>/bin:$PATH`, no muse/pyenv/setupmu2e in the shell):
`python -m unittest discover -s tests`. Use `OPENBLAS_NUM_THREADS=1`; keep tests short (toy models, few toys, `timeout` set).
Send Combine output to log files; read only their tails.

## Rules
- Adding a study: write `studies/<name>.py` with `@study`, register it in `tasks.py` (defaults must match the function's: `check_registry` tests this), add a test and a README row.
- Results use the contract `{status, files, message, metadata}` with metrics flat in `metadata`. Tasks and runners never raise.
- Public types are ROOT/RooFit objects (TH1, RooRealVar, RooAbsPdf); numpy only inside functions. No wrapper classes for histograms or PDFs.
- Python only for drivers. Combine is run as a subprocess, one thread per job (`OPENBLAS_NUM_THREADS=1`); never more than 20 cores in total, and keep `jobs` small.
- Shareable package: no personal paths or usernames in code, docs or tests (use `__file__`, `$USER`, environment variables); no private analyses in examples; tests write to temporary directories.
- Do not run Combine fits on someone's production models unasked; use the toy builder for tests.
