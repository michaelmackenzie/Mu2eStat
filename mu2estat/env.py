"""Locate Combine and describe the environment.

Backends (environment variable MU2ESTAT_COMBINE_BACKEND):
  local      (default) `combine` and `text2workspace.py` from PATH, i.e. an activated Combine environment.
  apptainer  the CVMFS container (MU2ESTAT_COMBINE_IMAGE, default below), run as `apptainer exec -B <dirs> <image> ...`.
             Only the Combine commands run in the container; parsing and plots stay in the calling Python.
"""

import os
import re
import shutil
import subprocess
import sys

DEFAULT_IMAGE = "/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cloud/combine-standalone:latest"
BACKENDS = ("local", "apptainer")


class EnvironmentError_(RuntimeError):
    """Not in a usable Combine environment."""


def backend():
    b = os.environ.get("MU2ESTAT_COMBINE_BACKEND", "local").strip().lower() or "local"
    if b not in BACKENDS:
        raise EnvironmentError_(f"MU2ESTAT_COMBINE_BACKEND={b!r}: use one of {', '.join(BACKENDS)}")
    return b


def image():
    return os.environ.get("MU2ESTAT_COMBINE_IMAGE", DEFAULT_IMAGE)


def _bind_paths(args, cwd=None):
    """Directories a containerized command needs: cwd and the parents of every absolute path in args (existing, or
    an output file whose directory exists)."""
    paths = [cwd] if cwd else []
    for a in args:
        for token in re.split(r"[=,:]", str(a)):
            if token.startswith("/") and os.path.exists(token):
                paths.append(token if os.path.isdir(token) else os.path.dirname(token))
            elif token.startswith("/") and os.path.isdir(os.path.dirname(token)):   # an output file to be created
                paths.append(os.path.dirname(token))
    return list(dict.fromkeys(os.path.realpath(p) for p in paths if p))


def wrap_command(command, cwd=None, extra_binds=()):
    """The command to execute for the active backend (the command itself for local)."""
    command = [str(c) for c in command]
    if backend() == "local":
        return command
    apptainer = shutil.which("apptainer") or shutil.which("singularity")
    if not apptainer:
        raise EnvironmentError_("MU2ESTAT_COMBINE_BACKEND=apptainer but neither apptainer nor singularity is on PATH")
    binds = list(dict.fromkeys(list(extra_binds) + _bind_paths(command, cwd)))
    cmd = [apptainer, "exec"]
    if binds:
        cmd += ["-B", ",".join(binds)]
    if cwd:
        cmd += ["--pwd", os.path.realpath(cwd)]
    return cmd + [image()] + command


def find_tool(name):
    """Path of a Combine tool for the local backend, or the bare name (resolved inside the container)."""
    if backend() == "apptainer":
        return name
    path = shutil.which(name)
    if not path:
        raise EnvironmentError_(
            f"'{name}' not found on PATH: Mu2eStat needs a Combine environment (conda cms-combine, see env/README.md; "
            "put its bin directory on PATH) or MU2ESTAT_COMBINE_BACKEND=apptainer")
    return path


def combine_version(timeout=60):
    """Combine version string, e.g. '11.1.0' (None if it cannot be determined)."""
    try:
        cmd = wrap_command([find_tool("combine"), "--version"])
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout).stdout
    except Exception:
        return None
    m = re.search(r"<<<\s*v([\d][\w.\-]*)\s*>>>", out)
    return m.group(1) if m else None


def root_version():
    """ROOT version of the active environment (root-config, else PyROOT), or None."""
    exe = shutil.which("root-config")
    if exe:
        try:
            return subprocess.run([exe, "--version"], stdout=subprocess.PIPE, text=True, timeout=30).stdout.strip() or None
        except Exception:
            pass
    try:
        import ROOT
        return ROOT.gROOT.GetVersion()
    except Exception:
        return None


def _module_version(name):
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return None


def environment_report(check_version=True):
    """Dict describing the environment: backend, tools, Combine library, versions, `ok` and `problems`."""
    from mu2ecombine.combine import find_library

    problems = []
    try:
        b = backend()
    except EnvironmentError_ as e:
        b, problems = "invalid", [str(e)]
    report = {"backend": b, "python": sys.version.split()[0], "python_executable": sys.executable,
              "combine": None, "text2workspace": None, "combine_library": None, "combine_version": None,
              "root_version": root_version(), "image": image() if b == "apptainer" else None,
              "conda_prefix": os.environ.get("CONDA_PREFIX"),
              "modules": {m: _module_version(m) for m in ("uproot", "numpy", "scipy", "matplotlib", "fastmcp")}}
    if b == "local":
        report["combine"] = shutil.which("combine")
        report["text2workspace"] = shutil.which("text2workspace.py")
        report["combine_library"] = find_library()
        for what in ("combine", "text2workspace", "combine_library"):
            if not report[what]:
                problems.append(f"{what.replace('_', ' ')} not found: activate the Combine environment (see env/README.md)")
    elif b == "apptainer":
        if not (shutil.which("apptainer") or shutil.which("singularity")):
            problems.append("apptainer/singularity not found on PATH")
        if not os.path.exists(image()):
            problems.append(f"container image {image()} not found")
    if report["root_version"] is None:
        problems.append("ROOT not found (needed by mu2ecombine model building)")
    for m in ("uproot", "numpy"):
        if report["modules"][m] is None:
            problems.append(f"Python module {m} missing")
    if check_version and not problems:
        report["combine_version"] = combine_version()
    report["ok"] = not problems
    report["problems"] = problems
    return report


def require_environment():
    """Raise EnvironmentError_ with a clear message unless Combine can be run."""
    rep = environment_report(check_version=False)
    combine_problems = [p for p in rep["problems"] if "ROOT" not in p and "module" not in p]
    if combine_problems:
        raise EnvironmentError_("; ".join(combine_problems))
    return rep
