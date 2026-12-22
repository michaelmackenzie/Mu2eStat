"""Run text2workspace.py and combine as logged subprocesses, and parse their outputs.

Nothing here raises for a failed run: `CombineResult` carries the return code, the log path and an `error` string. The
parsers read Combine's output files with uproot (the fit-diagnostics nuisance table needs PyROOT) and return plain dicts.
"""

import glob
import json
import math
import os
import shlex
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field

from . import env

# One thread per Combine job: OpenBLAS would otherwise start a thread per core of a shared node.
SINGLE_THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

MASS = "120"   # Combine's default mass label in output file names


@dataclass
class CombineResult:
    command: list
    returncode: int
    log_path: str
    root_file: str = None
    elapsed: float = 0.
    error: str = None
    method: str = None

    @property
    def ok(self):
        return self.returncode == 0 and self.error is None and (self.root_file is None or os.path.isfile(self.root_file))

    def to_dict(self):
        d = asdict(self)
        d["ok"] = self.ok
        return d

    def log_tail(self, n=20):
        try:
            with open(self.log_path) as f:
                return "".join(f.readlines()[-n:])
        except OSError:
            return ""


def _execute(command, cwd, log_path, timeout, method=None, root_pattern=None):
    """Run a command with its output in log_path; never raises."""
    start = time.time()
    command = [str(c) for c in command]
    result = CombineResult(command=command, returncode=-1, log_path=log_path, method=method)
    try:
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        os.makedirs(cwd, exist_ok=True)
        full = env.wrap_command(command, cwd=cwd, extra_binds=[os.path.dirname(os.path.abspath(log_path))])
        child_env = dict(os.environ, **SINGLE_THREAD_ENV)
        with open(log_path, "w") as log:
            log.write(" ".join(shlex.quote(c) for c in command) + "\n\n")
            log.flush()
            try:
                proc = subprocess.run(full, cwd=cwd, env=child_env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                                      start_new_session=True)
                result.returncode = proc.returncode
            except subprocess.TimeoutExpired:
                result.returncode = -9
                result.error = f"timed out after {timeout} s"
                log.write(f"\n[mu2estat] timed out after {timeout} s\n")
        if result.returncode not in (0, -9):
            result.error = f"exit status {result.returncode}"
        if root_pattern:
            files = [f for f in glob.glob(os.path.join(cwd, root_pattern)) if os.path.getmtime(f) >= start - 1.]
            if files:
                result.root_file = max(files, key=os.path.getmtime)
            elif result.error is None:
                result.error = f"no output file matching {root_pattern}"
    except Exception as e:   # environment problems, unwritable directories, ...
        result.error = f"{type(e).__name__}: {e}"
    result.elapsed = time.time() - start
    return result


def text2workspace(card, out, options=None, workdir=None, timeout=300, log_path=None):
    """text2workspace.py card -o out [options]; runs in the card's directory (shape paths are relative to it).

    options: extra arguments (list, or a string such as the `t2w_options` of a mu2ecombine model.json). The default is
    Combine's standard physics model, so pass the multiSignalModel options for models with several POIs/signals."""
    card, out = os.path.abspath(card), os.path.abspath(out)
    if isinstance(options, str):
        options = shlex.split(options)
    elif options and any(" " in o for o in options):
        options = [t for o in options for t in shlex.split(o)]
    try:
        exe = env.find_tool("text2workspace.py")
    except env.EnvironmentError_ as e:
        return CombineResult(["text2workspace.py", card], -1, log_path or out + ".log", error=str(e), method="text2workspace")
    command = [exe, os.path.basename(card), "-o", out] + list(options or [])
    r = _execute(command, os.path.dirname(card), log_path or os.path.splitext(out)[0] + "_t2w.log", timeout, "text2workspace")
    if r.error is None and os.path.isfile(out):
        r.root_file = out
    elif r.error is None:
        r.error = f"workspace {out} was not created"
    return r


def run_combine(workspace, method, args=(), name="mu2estat", workdir=".", timeout=300, log_path=None):
    """combine -M <method> <workspace> -n .<name> [args] in workdir.

    Returns a CombineResult; root_file is the newest higgsCombine.<name>.<method>.mH*.root written by this run. Output
    files of an earlier run with the same name are removed first."""
    workdir = os.path.abspath(workdir)
    workspace = os.path.abspath(workspace)
    if isinstance(args, str):
        args = shlex.split(args)
    try:
        exe = env.find_tool("combine")
    except env.EnvironmentError_ as e:
        return CombineResult(["combine", "-M", method, workspace], -1, log_path or os.path.join(workdir, name + ".log"),
                             error=str(e), method=method)
    pattern = f"higgsCombine.{name}.{method}.mH{MASS}*.root"
    for old in glob.glob(os.path.join(workdir, pattern)):
        os.remove(old)
    command = [exe, "-M", method, workspace, "-n", f".{name}"] + [str(a) for a in args]
    log_path = log_path or os.path.join(workdir, "logs", f"{name}_{method}.log")
    return _execute(command, workdir, log_path, timeout, method, pattern)


# -- parsers ----------------------------------------------------------------------------------------------------------

QUANTILES = {-1.0: "obs", 0.025: "exp_m2", 0.16: "exp_m1", 0.5: "exp_0", 0.84: "exp_p1", 0.975: "exp_p2"}


# uproot's type parsing (pyparsing) is not thread-safe, and the studies read results from parallel worker threads
_UPROOT_LOCK = threading.RLock()


def _uproot():
    import uproot
    return uproot


def read_limit_tree(path):
    """The rows of the 'limit' tree as a dict of numpy arrays."""
    with _UPROOT_LOCK, _uproot().open(path) as f:
        return {k: v for k, v in f["limit"].arrays(library="np").items()}


def parse_asymptotic_limits(path):
    """{obs, exp_m2, exp_m1, exp_0, exp_p1, exp_p2} from an AsymptoticLimits file (missing quantiles are absent, e.g.
    no `obs` with --run blind)."""
    t = read_limit_tree(path)
    out = {}
    for q, lim in zip(t["quantileExpected"], t["limit"]):
        key = QUANTILES.get(round(float(q), 3))
        if key:
            out[key] = float(lim)
    return out


def parse_hybridnew(path):
    """{limit, limit_err} of a HybridNew file (first row of the limit tree; for --significance the limit is the Z), and
    `quantile` (-1: observed data, else the expected quantile of --expectedFromGrid)."""
    t = read_limit_tree(path)
    out = {"limit": float(t["limit"][0]), "limit_err": float(t["limitErr"][0]) if "limitErr" in t else float("nan")}
    out["quantile"] = float(t["quantileExpected"][0]) if "quantileExpected" in t else -1.
    return out


def parse_significance(path):
    """Significance (or p-value with --pvalue) of a Significance file: the first row of the limit tree."""
    t = read_limit_tree(path)
    return float(t["limit"][0])


def parse_multidimfit(path, index=None):
    """MultiDimFit output: {'best': {...}, 'grid': {branch: array}} (best fit = first row; grid arrays include every row, the best-fit row first).

    Branch names are Combine's (r, deltaNLL, nll, nll0, ...); `index` names a discrete parameter to keep."""
    import numpy as np
    t = read_limit_tree(path)
    skip = {"quantileExpected"}
    rows = len(t["limit"])
    best = {k: float(v[0]) for k, v in t.items() if k not in skip and v.ndim == 1}
    grid = {k: np.asarray(v, dtype=float) for k, v in t.items() if k not in skip and v.ndim == 1}
    return {"best": best, "grid": grid, "rows": rows, "index": index}


def count_toys(path):
    """Number of toys in a GenerateOnly --saveToys file."""
    with _UPROOT_LOCK, _uproot().open(path) as f:
        if "toys" not in f:
            return 0
        return len({k.split(";")[0] for k in f["toys"].keys() if k.startswith("toy_")})


def parse_fit_diagnostics_trees(path, tree="tree_fit_sb"):
    """The per-fit tree of a toy FitDiagnostics file (tree_fit_sb or tree_fit_b) as numpy arrays."""
    with _UPROOT_LOCK, _uproot().open(path) as f:
        if tree not in f:
            return {}
        return {k: v for k, v in f[tree].arrays(library="np").items() if v.ndim == 1}


def parse_fit_diagnostics(path, poi="r"):
    """Fit summary of a (non-toy) FitDiagnostics file: statuses of fit_s/fit_b, the POI and its errors, and the nuisance
    pulls of the s+b fit. Needs PyROOT for the RooFitResult objects. Missing pieces are left out.

    pulls: {name: {value, error, prefit_value, prefit_error, pull}} with pull = (value - prefit)/prefit_error (NaN, written
    as null in JSON, for parameters without a prefit constraint)."""
    out = {}
    try:
        trees = parse_fit_diagnostics_trees(path)
        if trees and poi in trees:
            out["fit_sb"] = {k: float(trees[k][0]) for k in (poi, poi + "Err", poi + "LoErr", poi + "HiErr", "fit_status", "nll_min")
                             if k in trees and len(trees[k])}
    except Exception as e:
        out["tree_error"] = f"{type(e).__name__}: {e}"
    try:
        import ROOT
        ROOT.gROOT.SetBatch(True)
        f = ROOT.TFile.Open(path)
        if not f or f.IsZombie():
            raise OSError(f"cannot open {path}")
        for key, label in (("fit_s", "fit_s"), ("fit_b", "fit_b")):
            res = f.Get(key)
            if res:
                out[label] = {"status": int(res.status()), "cov_qual": int(res.covQual()), "min_nll": float(res.minNll())}
        res, pre = f.Get("fit_s"), f.Get("nuisances_prefit")
        pulls = {}
        if res:
            prefit = {}
            if pre:
                for v in pre:
                    prefit[v.GetName()] = (v.getVal(), v.getError())
            for v in res.floatParsFinal():
                n = v.GetName()
                if n == poi:
                    out.setdefault("poi", {})[n] = {"value": v.getVal(), "error": v.getError(),
                                                     "lo": v.getErrorLo(), "hi": v.getErrorHi()}
                    continue
                pv, pe = prefit.get(n, (float('nan'), 0.))   # unconstrained parameters have no pull
                pulls[n] = {"value": v.getVal(), "error": v.getError(), "prefit_value": pv, "prefit_error": pe,
                            "pull": (v.getVal() - pv) / pe if pe > 0 else float("nan")}
        out["pulls"] = pulls
        f.Close()
    except Exception as e:
        out["root_error"] = f"{type(e).__name__}: {e}"
    return out


def json_safe(obj):
    """Make nested dicts/lists/numpy values JSON-serializable (NaN/inf become None)."""
    try:
        import numpy as np
    except ImportError:
        np = None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if np is not None and isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if np is not None and isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(json_safe(obj), f, indent=1)
