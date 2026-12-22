"""MCP server for Mu2eStat: thin wrappers over the task registry (tasks.TASKS) and the builders.

Start it in the Combine environment:  python -m mu2estat.mcp [--transport stdio|http] [--host H] [--port P]
(or `python -m mu2estat serve ...`). Every model build and every task runs in a subprocess of the command line
(`python -m mu2estat build|run ... --json`), so a ROOT crash or a timeout cannot take the server down and concurrent
calls are isolated. The registry stays the single source of parameter schemas and metrics.
"""

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time

from . import __version__, env, runner
from .studies._common import result
from .tasks import TASKS, ParamError

PACKAGE_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

INSTRUCTIONS = """\
Mu2eStat: statistical analysis with Combine for Mu2e. Chain: histograms (ROOT files made by Mu2eEvtAna, outside this
server) -> a model builder -> tasks that run Combine on the model.
- A model builder is a Python file with build(outdir, **params) -> model directory; it uses mu2ecombine to write
  datacards, shapes and model.json. Use build_model(builder, params, out_dir), then describe_model(model_dir).
  A builder is a file path or an importable module name. Without builder code, the generic builder
  mu2estat.config_builder builds from a JSON config (params: config=<json> plus dotted overrides such as scale.cosmics);
  describe_config(config) lists
  its samples and the override knobs (scale.<sample>, lnN.<name>, ...) and validate_config(config, overrides) checks a
  config and overrides before any run (no ROOT needed).
  fit_process(config, channel, process, overrides) builds ONE process alone (shape fit + figures) to debug a shape choice;
  compare_models(a, b) compares two written models (cards, rates, fits, shapes bin by bin, workspace parameters).
  A counting block in the config also writes the cut-and-count model to <model>/cc (a model directory like any other).
- Tasks (list_tasks, describe_task) take a model (a model directory with combined.txt, a datacard or a workspace) or a
  builder to build it first. run_task returns {status, files, message, metadata}; metrics are flat in metadata.
- Conventions: limits are on the signal strength r unless the builder defines other POIs; default CL is 0.90
  (parameter cl); 'asimov' data is background-only unless expect_signal is set. The exposure scan needs a 'yieldScale'
  rate parameter in the model.
- Runs are subprocesses with a timeout parameter (seconds, whole call). Output directories default under
  $MU2ESTAT_WORK_ROOT (else $TMPDIR, else /tmp/$USER/mu2estat); an existing non-empty out_dir is refused unless
  overwrite=true. Call environment() first if Combine seems missing. Paths must be visible to the server's host.
"""


def work_root():
    root = os.environ.get("MU2ESTAT_WORK_ROOT")
    if not root:
        tmp = os.environ.get("TMPDIR")
        root = os.path.join(tmp, "mu2estat") if tmp else os.path.join("/tmp", os.environ.get("USER", "user"), "mu2estat")
    return root


def resolve_out_dir(out_dir, label, overwrite=False):
    """(path, error): the output directory, defaulting under the work root; refuse a non-empty existing one."""
    if not out_dir:
        os.makedirs(work_root(), exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        return tempfile.mkdtemp(prefix=f"{label}_{stamp}_", dir=work_root()), None
    out_dir = os.path.abspath(os.path.expanduser(out_dir))
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        return None, f"out_dir {out_dir} exists and is not a directory"
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not overwrite:
        return None, f"out_dir {out_dir} exists and is not empty; choose another directory or pass overwrite=true"
    return out_dir, None


def _sub_env():
    e = dict(os.environ)
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        e.setdefault(v, "1")
    e["PYTHONPATH"] = PACKAGE_ROOT + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    return e


def _fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(_fmt(x) for x in v)
    return str(v)


def _kv(flag, d):
    out = []
    for k, v in (d or {}).items():
        out += [flag, f"{k}={_fmt(v)}"]
    return out


class _CoreBudget:
    """Server-wide cap on cores used by concurrent runs (shared interactive nodes have a core limit).

    Each run reserves `cores` (its `jobs` parameter, else 1) out of MU2ESTAT_MAX_CORES (default 8) and waits
    while the budget is exhausted; a request above the cap is clamped to the cap so it can still run alone.
    """

    def __init__(self, total):
        self.total = max(1, int(total))
        self.used = 0
        self._cv = threading.Condition()

    def acquire(self, cores, timeout):
        cores = min(max(1, int(cores)), self.total)
        with self._cv:
            if not self._cv.wait_for(lambda: self.used + cores <= self.total, timeout=timeout):
                return 0
            self.used += cores
        return cores

    def release(self, cores):
        with self._cv:
            self.used -= cores
            self._cv.notify_all()


CORES = _CoreBudget(os.environ.get("MU2ESTAT_MAX_CORES", "8"))


def _run_cli(args, json_path, timeout, cores=1):
    """Run `python -m mu2estat <args> --json json_path` within the core budget; return the result contract."""
    t0 = time.monotonic()
    got = CORES.acquire(cores, timeout)
    if not got:
        return result("error", f"timeout: waited {timeout} s for {cores} free core(s) (MU2ESTAT_MAX_CORES={CORES.total}); "
                      "other runs are still active", timed_out=True)
    try:
        return _run_cli_now(args, json_path, max(1.0, timeout - (time.monotonic() - t0)))
    finally:
        CORES.release(got)


def _run_cli_now(args, json_path, timeout):
    """Run `python -m mu2estat <args> --json json_path` in its own process group; return the result contract."""
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    if os.path.exists(json_path):
        os.remove(json_path)
    log_path = os.path.splitext(json_path)[0] + ".server.log"
    cmd = [sys.executable, "-m", "mu2estat"] + args + ["--json", json_path]
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_sub_env(), start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            return result("error", f"timeout: no result after {timeout} s (the process was killed); partial output and logs are "
                          f"under {os.path.dirname(json_path)}; raise the timeout parameter or reduce the work",
                          timed_out=True, log=log_path)
    if os.path.isfile(json_path):
        try:
            with open(json_path) as f:
                return json.load(f)
        except ValueError:
            pass
    tail = ""
    try:
        with open(log_path, errors="replace") as f:
            tail = f.read()[-600:]
    except OSError:
        pass
    return result("error", f"the subprocess exited with status {rc} without a result; log {log_path}: ...{tail}", log=log_path)


def environment():
    rep = env.environment_report()
    rep["mu2estat_version"] = __version__
    rep["work_root"] = work_root()
    return runner.json_safe(rep)


def list_tasks():
    return {"tasks": [{"name": t.name, "description": t.description, "metrics": list(t.metrics)} for t in TASKS.values()]}


def describe_task(name):
    t = TASKS.get(name)
    if t is None:
        return result("error", f"unknown task '{name}'; available: {sorted(TASKS)}")
    d = t.to_dict()
    d["input_schema"] = t.input_schema()
    d["note"] = "run_task takes model (or card) or builder; 'model' and 'workdir' above are given by those arguments and out_dir"
    return d


def _builder_arg(builder):
    """A builder given as a file path or an importable dotted module name (as `load_builder`, the CLI and the kit):
    -> (reference for --builder, None) or (None, error message)."""
    from . import kit
    if not isinstance(builder, str) or not builder:
        return None, "builder is required: a builder file or an importable module name"
    ref = kit._builder_ref(builder)
    if kit._is_module(ref):
        import importlib.util
        try:
            found = importlib.util.find_spec(ref) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            return None, f"builder not found: {builder} is neither an existing file nor an importable module"
    elif not os.path.isfile(ref):
        return None, f"builder file not found: {builder}"
    return ref, None


def build_model(builder, params=None, out_dir=None, overwrite=False, timeout=600):
    """Build a model with `builder` (a .py file path or an importable dotted module name such as mu2estat.config_builder).
    `params` are the builder parameters (dotted override keys of the config builder, e.g. {"config": "cfg.json",
    "scale.cosmics": 1.2}, are passed as given); the model goes to out_dir."""
    out, err = resolve_out_dir(out_dir, "model", overwrite)
    if err:
        return result("error", err)
    ref, err = _builder_arg(builder)
    if err:
        return result("error", err)
    return _run_cli(["build", "--builder", ref, "--out", out] + _kv("--param", params),
                    os.path.join(out + ".meta", "build.json"), timeout)


def run_task(task, model=None, card=None, params=None, out_dir=None, builder=None, build_params=None, overwrite=False, timeout=1800):
    """Run a task on a model (model/card) or on one built first by `builder` (a file path or a dotted module name such as
    mu2estat.config_builder) with `build_params` (dotted override keys, e.g. {"config": "cfg.json", "scale.cosmics": 1.2})."""
    spec = TASKS.get(task)
    if spec is None:
        return result("error", f"unknown task '{task}'; available: {sorted(TASKS)}")
    try:
        spec.prepare(params)               # fail fast on bad parameters, before any subprocess
    except ParamError as e:
        return result("error", str(e))
    model = model or card
    if bool(model) == bool(builder):
        return result("error", "give exactly one of model/card or builder")
    if model:
        model = os.path.abspath(os.path.expanduser(model))
        if not os.path.exists(model):
            return result("error", f"model not found: {model}")
    else:
        builder, err = _builder_arg(builder)
        if err:
            return result("error", err)
    out, err = resolve_out_dir(out_dir, task, overwrite)
    if err:
        return result("error", err)
    args = ["run", task, "--out", out] + _kv("--param", params)
    args += ["--model", model] if model else ["--builder", builder] + _kv("--build-param", build_params)
    cores = (params or {}).get("jobs", 1)
    try:
        cores = int(cores)
    except (TypeError, ValueError):
        cores = 1
    return _run_cli(args, os.path.join(out, "mcp_result.json"), timeout, cores=cores)


def _card_summary(card):
    """Minimal fallback summary from a datacard: bins, processes, rates, systematics names."""
    bins, procs, rates, nuis = [], [], [], []
    with open(card) as f:
        for line in f:
            w = line.split()
            if not w:
                continue
            if w[0] == "bin" and bins == [] and len(w) > 1 and not procs:
                bins = w[1:]
            elif w[0] == "process" and not procs and not w[1].lstrip("-").isdigit():
                procs = w[1:]
            elif w[0] == "rate":
                rates = w[1:]
            elif len(w) > 2 and w[1] in ("lnN", "lnU", "shape", "shapeN2", "shape?", "gmN", "param"):
                nuis.append(w[0])
    return {"source": "datacard", "bins": bins, "processes": procs, "rates": rates, "nuisances": nuis}


def describe_model(model_dir):
    p = os.path.abspath(os.path.expanduser(model_dir))
    d = p if os.path.isdir(p) else os.path.dirname(p)
    mj = os.path.join(d, "model.json")
    if os.path.isfile(mj):
        with open(mj) as f:
            m = json.load(f)
        chans, nuis = {}, set()
        for cname, c in m.get("channels", {}).items():
            procs = {}
            for pn, pr in c.get("processes", {}).items():
                procs[pn] = {"rate": pr.get("rate"), "signal": bool(pr.get("signal")), "nuisances": pr.get("nuisances", [])}
                nuis.update(pr.get("nuisances", []))
            o = c.get("observable", {})
            chans[cname] = {"mode": c.get("mode"), "observable": o.get("name"), "range": o.get("range"), "bins": o.get("bins"),
                            "blind": c.get("blind"), "data": c.get("data"), "processes": procs}
        return {"status": "success", "source": "model.json", "name": m.get("name"), "model_dir": d,
                "pois": m.get("pois", {}), "channels": chans, "nuisances": sorted(nuis),
                "card": os.path.join(d, "combined.txt") if os.path.isfile(os.path.join(d, "combined.txt")) else None}
    card = p if os.path.isfile(p) and p.endswith(".txt") else os.path.join(d, "combined.txt")
    if os.path.isfile(card):
        s = _card_summary(card)
        s.update(status="success", model_dir=d, card=card, note="no model.json: summary parsed from the datacard")
        return s
    return result("error", f"no model.json or datacard found under {p}")


def describe_config(config):
    """Describe a config_builder JSON file (path): its samples, channels, uncertainties and `knobs`, the flat override keys
    (scale.<sample>, exposure.<sample>, lnN.<name>, window_lo.<channel>, ...) valid for this config with type and current
    value. Reads no ROOT file. `problems` lists schema errors (then no knobs)."""
    from . import config_builder
    return json.loads(json.dumps(config_builder.describe_config(os.path.abspath(os.path.expanduser(config))), default=str))


def validate_config(config, overrides=None):
    """Validate a config_builder JSON file (path) and flat overrides (e.g. {"scale.cosmics": 1.2}) without building anything
    or reading ROOT files: {ok, problems, message}; problems name the offending key paths."""
    from . import config_builder
    return config_builder.validate_report(os.path.abspath(os.path.expanduser(config)), overrides or {})


def fit_process(config, channel, process, overrides=None, reference=None, out_dir=None, overwrite=False, timeout=600):
    """Build ONE process of one channel of a config_builder JSON file (schema /2) alone, to develop or debug its shape: a fitted
    shape is fit (and its variations refit), a template built, an envelope fit. `overrides` are the flat override keys of the
    config (describe_config lists them), e.g. {"function.set_75.cosmic": "chebychev", "order.set_75.cosmic": 3,
    "hist_dir": "/path/to/hists"}. Returns {status, files, message, metadata}: the figures (fit, linear and log) are the files; metadata holds
    kind, rate, mc_rel_error, treatment (what the builder did with the process), fit (function, fit_status, chi2, ndf,
    params, at_limit, fit_range) or envelope, and the figure paths. `reference`: a model directory built from the same
    config: metadata.reference then says whether the fit reproduces its model.json (parameters, chi2). No model is written."""
    out, err = resolve_out_dir(out_dir, "fit_process", overwrite)
    if err:
        return result("error", err)
    cfg = os.path.abspath(os.path.expanduser(str(config)))
    if not os.path.isfile(cfg):
        return result("error", f"config not found: {cfg}")
    args = ["fit-process", cfg, str(channel), str(process), "--out", out] + _kv("--param", overrides)
    if reference:
        args += ["--reference", os.path.abspath(os.path.expanduser(str(reference)))]
    return _run_cli(args, os.path.join(out + ".meta", "fit_process.json"), timeout)


def compare_models(a, b, rel_tol=1e-6, abs_tol=1e-12, out_dir=None, overwrite=False, timeout=600):
    """Compare two written models (model directories A and B) as the `compare_models` task: the card lines (comments and line
    order reported separately), the rate and kind of every process, the fits, every histogram of shapes/<channel>.root bin by bin,
    and the workspaces (variables, data sets, PDFs on a grid). Two numbers agree if |b-a| <= abs_tol + rel_tol*max(|a|,|b|).
    metadata.identical is 1 if nothing differs beyond the tolerances; the counts and the largest relative differences are
    flat metrics, and compare.json (a file) lists the differences."""
    for label, m in (("a", a), ("b", b)):
        if not m or not os.path.exists(os.path.abspath(os.path.expanduser(str(m)))):
            return result("error", f"model {label} not found: {m}")
    return run_task("compare_models", model=a, params={"other": os.path.abspath(os.path.expanduser(str(b))), "rel_tol": rel_tol,
                                                         "abs_tol": abs_tol}, out_dir=out_dir, overwrite=overwrite, timeout=timeout)


def make_server():
    from fastmcp import FastMCP
    from typing import Any
    from . import kit
    mcp = FastMCP("mu2estat", instructions=INSTRUCTIONS, version=__version__)
    for fn in (environment, list_tasks, describe_task, build_model, run_task, describe_model, describe_config, validate_config,
               fit_process, compare_models):
        mcp.tool(fn)

    # Mu2eBO contract tools (always on; see kit.py). Explicit annotations: the contract replies are JSON objects.
    @mcp.tool(name="submit")
    def submit(name: str, params: dict[str, Any], files: list[dict[str, Any]] | None = None,
               inputs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Mu2eBO contract: start a task run in the background; the handle is the name. params: task, builder, input_param,
        build_params, timeout_s, task parameters and numeric builder parameters (see the kit section of the README)."""
        return kit.submit(name, params, files, inputs)

    @mcp.tool(name="status")
    def status(handle: str) -> dict[str, Any]:
        """Mu2eBO contract: {state: working|completed|failed|cancelled, message, poll_ms, progress}."""
        return kit.status(handle)

    @mcp.tool(name="results")
    def results(handle: str) -> dict[str, Any]:
        """Mu2eBO contract: {metrics, files, metadata} of a completed job (metrics: the task's declared metrics)."""
        return kit.results(handle)

    @mcp.tool(name="check")
    def check(name: str, params: dict[str, Any], files: list[dict[str, Any]] | None = None,
              inputs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Mu2eBO contract preflight: {ok, message}: environment, task, builder file, parameters, input files."""
        return kit.check(name, params, files, inputs)

    @mcp.tool(name="describe")
    def describe(params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Mu2eBO contract: {params, metrics, accepts_lists}. Optional params (a step's build params, e.g. builder
        mu2estat.config_builder + config=<json>) adds `builder_knobs`: the flat override keys of that config."""
        return kit.describe(params)

    @mcp.tool(name="cancel")
    def cancel(handle: str) -> dict[str, Any]:
        """Mu2eBO contract: kill the job's process group; {state}."""
        return kit.cancel(handle)
    return mcp


TOOL_NAMES = ("environment", "list_tasks", "describe_task", "build_model", "run_task", "describe_model",
              "describe_config", "validate_config", "fit_process", "compare_models",
              "submit", "status", "results", "check", "describe", "cancel")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m mu2estat.mcp", description="Mu2eStat MCP server (run in the Combine environment)")
    ap.add_argument("--transport", choices=("stdio", "http", "streamable-http"), default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    srv = make_server()
    if a.transport == "stdio":
        srv.run(transport="stdio", show_banner=False)
    else:
        srv.run(transport="http", host=a.host, port=a.port, show_banner=False)
    return 0
