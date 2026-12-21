"""Mu2eBO native contract kit ("statkit"): the submit / status / results / check / describe / cancel tools.

Mu2eBO's evaluator contract (core/contract.py of Mu2eBO) lets an MCP server join a study with one kits.toml entry.
These functions are registered by mcp_server.make_server next to the interactive tools. A job is one task run
(`python -m mu2estat run <task> --builder B ...`), started in the background in its own process group inside the server's
core budget, with all state on disk under the kit state directory, so status/results/cancel survive a server restart.

Parameters of `submit` (`params`, a flat JSON object: study keys + the step's fixed values + mapped knobs):
  task          task name (list_tasks), default "limits"
  builder       model builder file (build(outdir, **params)); required (a study key in kits.toml)
  input_param   builder parameter that receives the step's input files, default "hist_files"
  build_params  extra builder parameters as one string "k=v;k=v" (',' separates if there is no ';')
  timeout_s     kill the job after this many seconds (default 3600)
  combine_args  extra Combine command-line arguments as one string, shlex-split (e.g. "--noFitAsimov --rAbsAcc 0.001"); applied
                to the task's own options (a user option replaces the task's own occurrence; --freezeParameters/--setParameters merge) and recorded in the result metadata (`extra_args`) and
                the job log. Same as the task parameter extra_args (both given: extra_args first); never sent to the builder.
  anything else a task parameter when the task declares one of that name (cl, expect_signal, jobs, ...), else a builder
                parameter (numbers, e.g. window_lo, signal_scale). A name that is both goes to the task.
Input files: the FileRefs in `files` (the study's declared files) then `inputs` (the outputs of the step's files_from steps)
are given to the builder, comma-joined, as parameter `input_param`: a file:// uri as its local path, a root:// uri unchanged.
For `mu2estat.config_builder` the kit also sets `inputs_param` to `input_param`, and the config's samples take those files
through `"input": "<pattern>"` (docs/config_builder.md, "Inputs from a workflow step"); `check` verifies the match.
Metrics returned by `results`: the task's declared metrics (tasks.TASKS[task].metrics) that the run produced as finite
numbers. `significance_exp` / `pvalue_exp` (and `significance_obs` / `pvalue_obs`) are metrics of the `significance` task
(`task: significance`, `signal_strength`, `data`); the `limits` task does not produce them. A declared metric the run did not produce is left out (Mu2eBO then fails the step by name).
"""

import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from urllib.parse import unquote, urlparse

from . import __version__, env
from .tasks import COMBINE_ARGS_ALIAS, TASKS, ParamError

VERSION = __version__
POLL_MS = 2000
DEFAULT_TIMEOUT_S = 3600.0
STATES = ("working", "completed", "failed", "cancelled")
RESERVED = ("task", "builder", "input_param", "build_params", "timeout_s", "combine_args")
_FILE_KINDS = {".root": "root", ".json": "json", ".txt": "text", ".log": "text", ".png": "png", ".pdf": "pdf", ".csv": "text"}


def state_dir():
    root = os.environ.get("MU2ESTAT_KIT_STATE_DIR")
    if not root:
        from .mcp_server import work_root
        root = os.path.join(work_root(), "kit")
    return os.path.abspath(os.path.expanduser(root))


def _safe_id(handle):
    safe = re.sub(r"[^A-Za-z0-9_.=+-]", "_", handle).lstrip(".") or "job"
    if safe != handle or len(safe) > 100:
        safe = safe[:80] + "-" + hashlib.sha1(handle.encode()).hexdigest()[:10]
    return safe


def _job_dir(handle):
    return os.path.join(state_dir(), "jobs", _safe_id(handle))


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _load(handle):
    path = os.path.join(_job_dir(handle), "job.json")
    if not os.path.isfile(path):
        raise ValueError(f"statkit: no job {handle!r}")
    return _read_json(path)


def _save(job):
    _write_json(os.path.join(_job_dir(job["name"]), "job.json"), job)


def _local_path(uri):
    """A FileRef uri as the string a builder reads: file:// -> its path; root:// (and anything else) unchanged."""
    if uri.startswith("file://"):
        return unquote(urlparse(uri).path)
    return uri


def input_files(files, inputs):
    return [_local_path(f["uri"]) for f in list(files or []) + list(inputs or []) if isinstance(f, dict) and f.get("uri")]


CONFIG_BUILDER = "mu2estat.config_builder"


def _builder_ref(builder):
    """A builder file as an absolute path; a dotted module name (mu2estat.config_builder) unchanged."""
    if builder.endswith(".py") or os.path.sep in builder or "~" in builder:
        return os.path.abspath(os.path.expanduser(builder))
    return builder


def _is_module(builder):
    return not (builder.endswith(".py") or os.path.sep in builder)


def split_params(params):
    """Route the flat `params`: -> (task, builder, input_param, task_params, build_params, timeout_s). Raises ValueError."""
    p = dict(params or {})
    task = str(p.pop("task", "limits"))
    spec = TASKS.get(task)
    if spec is None:
        raise ValueError(f"statkit: unknown task {task!r}; available: {sorted(TASKS)}")
    builder = p.pop("builder", None)
    if not builder or not isinstance(builder, str):
        raise ValueError("statkit: params['builder'] (the model builder file) is required")
    input_param = str(p.pop("input_param", "hist_files"))
    extra = p.pop("build_params", "") or ""
    combine_args = p.pop(COMBINE_ARGS_ALIAS, None)
    timeout_s = float(p.pop("timeout_s", DEFAULT_TIMEOUT_S))
    if not (timeout_s > 0 and math.isfinite(timeout_s)):
        raise ValueError(f"statkit: timeout_s must be a positive number, got {timeout_s!r}")
    task_params, build_params = {}, {}
    for item in re.split(r";" if ";" in extra else ",", extra):
        if item.strip():
            k, sep, v = item.partition("=")
            if not sep or not k.strip():
                raise ValueError(f"statkit: build_params entry {item!r} is not k=v")
            build_params[k.strip()] = v.strip()
    for k, v in p.items():
        if isinstance(v, (dict, list)) or v is None:
            raise ValueError(f"statkit: parameter {k!r} must be a string, number or bool, got {v!r}")
        if spec.param(k) is not None:
            task_params[k] = v
        else:
            build_params[k] = v
    if combine_args not in (None, ""):
        if spec.param("extra_args") is None:
            raise ValueError(f"statkit: task {task!r} takes no Combine arguments (combine_args)")
        if not isinstance(combine_args, str):
            raise ValueError(f"statkit: combine_args must be a string, got {combine_args!r}")
        task_params[COMBINE_ARGS_ALIAS] = combine_args
    try:
        spec.prepare(task_params)
    except ParamError as e:
        raise ValueError(f"statkit: {e}") from None
    return task, _builder_ref(builder), input_param, task_params, build_params, timeout_s


def _cli_args(job, out_dir):
    from .mcp_server import _kv
    task, builder, input_param, task_params, build_params, _ = split_params(job["params"])
    bp = dict(build_params)
    files = input_files(job["files"], job["inputs"])
    if files:
        bp[input_param] = ",".join(files)
        if builder == CONFIG_BUILDER:
            bp.setdefault("inputs_param", input_param)     # the config builder reads the files from the parameter the kit used
    return (["run", task, "--out", out_dir, "--builder", builder] + _kv("--param", task_params) + _kv("--build-param", bp),
            int(float(task_params.get("jobs", 1) or 1)))


# --- running -----------------------------------------------------------------------------------------------------

_LOCK = threading.Lock()
_PROCS = {}       # handle -> Popen of this server process (to reap and poll); {} entries for queued jobs mean "launcher thread"
_LAUNCHERS = set()


def _launch(handle):
    """Thread body: wait for the core budget, start the process, write pid/pgid, reap it. Disk is the source of truth."""
    from .mcp_server import CORES, _sub_env
    try:
        job = _load(handle)
        d = _job_dir(handle)
        out = os.path.join(d, "out")
        args, cores = _cli_args(job, out)
        got = CORES.acquire(cores, timeout=job["timeout_s"])
        if not got:
            _fail(job, "no free core in the server budget before the timeout (MU2ESTAT_MAX_CORES)")
            return
        try:
            if _load(handle).get("cancelled"):
                return
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "-m", "mu2estat"] + args + ["--json", os.path.join(out, "mcp_result.json")]
            with open(os.path.join(d, "job.log"), "w") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_sub_env(), start_new_session=True)
            with _LOCK:
                _PROCS[handle] = proc
            job = _load(handle)
            job.update(pid=proc.pid, started_at=time.time(), deadline=time.time() + job["timeout_s"])
            _save(job)
            try:
                proc.wait(timeout=job["timeout_s"])
            except subprocess.TimeoutExpired:
                _killpg(proc.pid)
                proc.wait()
                job = _load(handle)
                job["timed_out"] = True
                _save(job)
        finally:
            CORES.release(got)
    except Exception as e:     # never let the thread die silently: leave a reason on disk
        try:
            _fail(_load(handle), f"{type(e).__name__}: {e}")
        except Exception:
            pass
    finally:
        with _LOCK:
            _LAUNCHERS.discard(handle)
            _PROCS.pop(handle, None)


def _fail(job, message):
    job["error"] = message
    _save(job)


def _start_launcher(handle):
    with _LOCK:
        if handle in _LAUNCHERS:
            return
        _LAUNCHERS.add(handle)
    threading.Thread(target=_launch, args=(handle,), daemon=True, name=f"statkit-{handle}").start()


def _killpg(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _alive(job, handle):
    """Is the job's process running? In-process: the Popen; after a server restart: the pid (zombie = dead)."""
    with _LOCK:
        proc = _PROCS.get(handle)
    if proc is not None:
        return proc.poll() is None
    pid = job.get("pid")
    if not pid:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def _result(job):
    path = os.path.join(_job_dir(job["name"]), "out", "mcp_result.json")
    if os.path.isfile(path):
        try:
            return _read_json(path)
        except ValueError:
            return None
    return None


def _status_of(job):
    """(state, message) from the disk record, the process and the result file."""
    handle = job["name"]
    if job.get("cancelled"):
        return "cancelled", "cancelled"
    res = _result(job)
    if res is not None and not _alive(job, handle):
        if res.get("status") == "success":
            return "completed", ""
        return "failed", str(res.get("message", "the task reported an error"))[:2000]
    if job.get("error"):
        return "failed", job["error"]
    if job.get("pid"):
        if _alive(job, handle):
            if job.get("deadline") and time.time() > job["deadline"] + 5:     # the launcher thread is gone (restart)
                _killpg(job["pid"])
                return "failed", f"timeout: still running {job['timeout_s']} s after the start; killed"
            return "working", f"running (pid {job['pid']})"
        if job.get("timed_out"):
            return "failed", f"timeout: no result after {job['timeout_s']} s; the process was killed; see {_job_dir(handle)}/job.log"
        return "failed", f"the process ended without a result; see {_job_dir(handle)}/job.log"
    # queued: no process yet. After a server restart nobody is launching it: start a launcher.
    _start_launcher(handle)
    return "working", "queued for the core budget"


# --- the contract tools --------------------------------------------------------------------------------------------

def submit(name, params, files=None, inputs=None):
    """Start the task in the background; idempotent by name (the same name with different params/files/inputs is refused)."""
    files, inputs = list(files or []), list(inputs or [])
    params = dict(params or {})
    split_params(params)                       # fail fast on a bad request
    new = {"name": name, "params": params, "files": files, "inputs": inputs}
    path = os.path.join(_job_dir(name), "job.json")
    if os.path.isfile(path):
        old = _read_json(path)
        if {k: old.get(k) for k in new} != new:
            raise ValueError(f"statkit: {name!r} was already submitted with different params, files or inputs")
        return {"handle": name}
    timeout_s = split_params(params)[5]
    _save(dict(new, submitted_at=time.time(), timeout_s=timeout_s, cancelled=False))
    _start_launcher(name)
    return {"handle": name}


def status(handle):
    job = _load(handle)
    state, message = _status_of(job)
    return {"state": state, "message": message, "poll_ms": POLL_MS, "progress": None}


def _file_ref(path, base):
    ext = os.path.splitext(path)[1].lower()
    return {"name": os.path.relpath(path, base), "uri": "file://" + os.path.abspath(path), "kind": _FILE_KINDS.get(ext, "file")}


def results(handle):
    job = _load(handle)
    state, message = _status_of(job)
    if state != "completed":
        raise ValueError(f"statkit: {handle!r} is {state}, not completed" + (f": {message}" if message else ""))
    res = _result(job)
    task = split_params(job["params"])[0]
    meta = res.get("metadata", {}) or {}
    metrics = {}
    for m in TASKS[task].metrics:
        v = meta.get(m)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            metrics[m] = float(v)
    out = os.path.join(_job_dir(handle), "out")
    files, seen = [], set()
    for f in list(res.get("files", [])) + [os.path.join(out, "mcp_result.json")]:
        f = os.path.abspath(f)
        if f not in seen and os.path.isfile(f):
            seen.add(f)
            files.append(_file_ref(f, out if f.startswith(out + os.sep) else os.path.dirname(f)))
    log = os.path.join(_job_dir(handle), "job.log")
    if os.path.isfile(log):
        files.append(_file_ref(log, os.path.dirname(log)))
    metadata = {k: v for k, v in meta.items() if k not in metrics and isinstance(v, (str, int, float, bool, type(None), list, dict))}
    metadata.update(task=task, mu2estat_version=VERSION, message=res.get("message", ""),
                    input_files=input_files(job["files"], job["inputs"]))
    return {"metrics": metrics, "files": files, "metadata": json.loads(json.dumps(metadata, default=str))}


def cancel(handle):
    job = _load(handle)
    state, _ = _status_of(job)
    if state in ("completed", "failed"):
        return {"state": state}
    job["cancelled"] = True
    _save(job)
    if job.get("pid"):
        _killpg(job["pid"])
    return {"state": "cancelled"}


def check(name, params, files=None, inputs=None):
    """Preflight: environment, task known, builder file present, parameters valid, input files visible."""
    try:
        task, builder, input_param, task_params, build_params, _ = split_params(params)
    except ValueError as e:
        return {"ok": False, "message": str(e)}
    if _is_module(builder):
        import importlib.util
        try:
            found = importlib.util.find_spec(builder) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            return {"ok": False, "message": f"statkit: builder module not found: {builder}"}
    elif not os.path.isfile(builder):
        return {"ok": False, "message": f"statkit: builder file not found: {builder}"}
    if builder == CONFIG_BUILDER:
        # config problems and unknown override keys fail here, before a job exists; every input-fed sample must find its
        # input files and every input file a sample (the builder's own resolver).
        from . import config_builder
        ov = {k: v for k, v in build_params.items() if k not in (input_param, "config")}
        ov.setdefault("inputs_param", input_param)
        rep = config_builder.validate_report(build_params.get("config", ""), ov)
        if not rep["ok"]:
            return {"ok": False, "message": "statkit: invalid config_builder request: " + "; ".join(rep["problems"])}
        rep = config_builder.check_inputs(build_params["config"], input_files(files, inputs), ov)
        if not rep["ok"]:
            return {"ok": False, "message": "statkit: config_builder inputs: " + rep["message"]}
    missing = [p for p in input_files(files, inputs) if not p.startswith("root://") and not os.path.isfile(p)]
    if missing:
        return {"ok": False, "message": f"statkit: input file(s) not found: {missing[:3]}"}
    try:
        rep = env.environment_report(check_version=False)
    except Exception as e:
        return {"ok": False, "message": f"statkit: environment check failed: {e}"}
    if not rep.get("ok", True):
        return {"ok": False, "message": f"statkit: Combine environment problem: {rep.get('problems')}"}
    return {"ok": True, "message": ""}


def builder_knobs(params):
    """The flat override keys of the config named by a step's params (builder mu2estat.config_builder + build param
    `config`, also inside `build_params` "k=v;..."), else None."""
    try:
        _, builder, _, _, build_params, _ = split_params(dict(params or {}, builder=(params or {}).get("builder", "x")))
    except ValueError:
        return None
    if builder != CONFIG_BUILDER or not build_params.get("config"):
        return None
    from . import config_builder
    d = config_builder.describe_config(build_params["config"])
    return {"config": build_params["config"], "problems": d["problems"], "knobs": d["knobs"]}


def describe(params_in=None):
    metrics = sorted({m for t in TASKS.values() for m in t.metrics})
    # metrics: every declared metric of every task, e.g. significance_exp from the `significance` task
    params = list(RESERVED) + sorted({p.name for t in TASKS.values() for p in t.params})
    out = {"params": params, "metrics": metrics, "accepts_lists": False}
    knobs = builder_knobs(params_in) if params_in else None
    if knobs is not None:
        out["builder_knobs"] = knobs
    return out
