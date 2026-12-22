"""Shared helpers of the studies: model/card resolution, standard Combine options, the result contract."""

import functools
import json
import os
import re
import shlex
import traceback
from dataclasses import dataclass, field

from .. import runner

# Fit settings of the mumep_ana studies: minimizer strategy 0 with a pre-fit scan for plain models; discretely profiled
# envelopes need strategy 1 and every function tried in each fit.
FIT_OPTIONS = ["--cminDefaultMinimizerStrategy=0", "--cminApproxPreFitTolerance", "0.1", "--cminPreScan", "--cminPreFit", "1",
               "--rAbsAcc", "0.01", "--rRelAcc", "0.01"]
DISCRETE_OPTIONS = ["--cminDefaultMinimizerStrategy=1", "--cminApproxPreFitTolerance", "0.1", "--cminPreScan", "--cminPreFit", "1",
                    "--rAbsAcc", "0.01", "--rRelAcc", "0.01", "--cminRunAllDiscreteCombinations",
                    "--X-rtd", "REMOVE_CONSTANT_ZERO_POINT=1", "--X-rtd", "MINIMIZER_freezeDisassociatedParams",
                    "--X-rtd", "MINIMIZER_multiMin_hideConstants"]
# Toy fits (legacy combine_bias_test.sh): strategy 1 with a pre-fit scan; the discrete settings do nothing without an envelope
BASE_BIAS_OPTIONS = ["--cminDefaultMinimizerStrategy=1", "--cminApproxPreFitTolerance", "0.1", "--cminPreScan", "--cminPreFit", "1",
                     "--cminRunAllDiscreteCombinations", "--X-rtd", "REMOVE_CONSTANT_ZERO_POINT=1",
                     "--X-rtd", "MINIMIZER_freezeDisassociatedParams", "--X-rtd", "MINIMIZER_multiMin_hideConstants"]
SCALE_PARAMETER = "yieldScale"
MAX_ASIMOV_MISMATCH = 0.05   # allowed difference between the Asimov observed limit and the median of the bands


class StudyError(RuntimeError):
    """A failure that is reported in the result (never propagates out of a task)."""


def result(status, message="", files=(), **metadata):
    """The result contract: {status: success|error, files, message, metadata}."""
    return {"status": status, "files": [str(f) for f in files], "message": message, "metadata": runner.json_safe(metadata)}


def study(func):
    """Decorator: a study never raises. Errors become an error result; result.json is written in the work directory."""
    @functools.wraps(func)
    def wrapper(model, workdir, **kwargs):
        workdir = os.path.abspath(workdir)
        try:
            os.makedirs(workdir, exist_ok=True)
            res = func(model, workdir, **kwargs)
        except StudyError as e:
            res = result("error", str(e))
        except Exception as e:
            res = result("error", f"{type(e).__name__}: {e}", traceback=traceback.format_exc().splitlines()[-6:])
        res["metadata"].setdefault("task", func.__name__)
        if kwargs.get("extra_args"):
            res["metadata"].setdefault("extra_args", kwargs["extra_args"])   # user-given Combine arguments (also in the log)
        try:
            path = os.path.join(workdir, "result.json")
            runner.write_json(path, res)
            if path not in res["files"]:
                res["files"].append(path)
        except OSError:
            pass
        return res
    return wrapper


@dataclass
class ModelInfo:
    card: str                 # absolute path of the datacard (or workspace .root)
    directory: str
    is_workspace: bool = False
    pois: dict = field(default_factory=dict)       # name -> (lo, hi)
    t2w_options: list = field(default_factory=list)
    discrete: list = field(default_factory=list)
    rate_params: list = field(default_factory=list)
    channels: dict = field(default_factory=dict)
    selected_poi: str = ""          # the POI the study reports (default: the first); see resolve_model(poi=)
    other_pois_mode: str = "fix"    # other POIs: 'fix' (set to 0 and frozen, as in the model's commands.sh) or 'float' (start at 0, profiled)

    @property
    def poi(self):
        return self.selected_poi or next(iter(self.pois), "r")

    @property
    def other_pois(self):
        """The POIs of the model other than the selected one (empty for a single-POI model)."""
        return [p for p in self.pois if p != self.poi]

    @property
    def poi_range(self):
        return tuple(self.pois.get(self.poi, (0., 20.)))

    @property
    def has_scale(self):
        return SCALE_PARAMETER in self.rate_params


def resolve_model(model, poi="", other_pois="fix"):
    """ModelInfo of a model directory (with combined.txt), a datacard, or a workspace .root file.

    poi: the signal-strength parameter the study reports (default: the model's first POI; it must be one of the POIs of
    a model directory's model.json). other_pois: what happens to the model's other POIs: 'fix' (set to 0 and frozen:
    each POI alone, as the model's commands.sh) or 'float' (start at 0 and profiled in the fit)."""
    if other_pois not in ("fix", "float"):
        raise StudyError(f"other_pois must be fix or float, not {other_pois!r}")
    path = os.path.abspath(str(model))
    if os.path.isdir(path):
        card = os.path.join(path, "combined.txt")
        if not os.path.isfile(card):
            raise StudyError(f"{path} has no combined.txt: pass a model directory written by `mu2estat build` or a card")
    elif os.path.isfile(path):
        card = path
    else:
        raise StudyError(f"model {path} does not exist")
    info = ModelInfo(card=card, directory=os.path.dirname(card), is_workspace=card.endswith(".root"))
    meta = os.path.join(info.directory, "model.json")
    if os.path.isfile(meta):
        with open(meta) as f:
            summary = json.load(f)
        info.pois = {k: tuple(v) for k, v in summary.get("pois", {}).items()}
        info.t2w_options = list(summary.get("t2w_options", []))
        info.channels = summary.get("channels", {})
    if poi:
        if info.pois and poi not in info.pois:
            raise StudyError(f"unknown POI {poi!r}; the model has {list(info.pois)}")
        info.selected_poi = poi
    info.other_pois_mode = other_pois
    if not info.is_workspace:
        with open(card) as f:
            text = f.read()
        info.discrete = re.findall(r"^(\S+)\s+discrete\b", text, flags=re.M)
        info.rate_params = sorted(set(re.findall(r"^(\S+)\s+rateParam\b", text, flags=re.M)))
    return info


def workspace_for(info, workdir, name="model", timeout=300, extra_options=()):
    """Path of the workspace of a model (built once per work directory with the model's own text2workspace options plus
    `extra_options`, e.g. ['--channel-masks'])."""
    if info.is_workspace:
        return info.card
    out = os.path.join(workdir, f"{name}.root")
    if os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(info.card):
        return out
    options = list(info.t2w_options) + list(extra_options)
    r = runner.text2workspace(info.card, out, options, timeout=timeout,
                              log_path=os.path.join(workdir, "logs", f"{name}_text2workspace.log"))
    if not r.ok:
        raise StudyError(f"text2workspace failed ({r.error}); see {r.log_path}")
    return out


def split_args(text):
    return shlex.split(text) if isinstance(text, str) else list(text or ())


MERGED_OPTIONS = ("--freezeParameters", "--setParameters")   # values are joined with ',' when the user repeats the option
REPEATABLE_OPTIONS = ("--X-rtd",)                             # the user's occurrences are added to the defaults


def _option_groups(tokens):
    """[[option name or None, option token, values...]]: each option with the values that follow it."""
    out = []
    for t in tokens:
        if (t.startswith("-") and not re.fullmatch(r"-\d[\d.eE+-]*", t)) or not out:
            out.append([t.split("=", 1)[0] if t.startswith("-") else None, t])
        else:
            out[-1].append(t)
    return out


def apply_extra(args, extra):
    """`args` with the user's extra Combine arguments applied. Combine rejects most options given twice, so a user option
    replaces the same option (and its values) of `args` and goes last; --freezeParameters and --setParameters are merged
    into the existing option (comma-joined, so the model's own frozen parameters stay frozen), and --X-rtd is added."""
    groups = _option_groups([str(a) for a in args])
    for g in _option_groups([str(a) for a in extra]):
        name = g[0]
        same = [x for x in groups if name is not None and x[0] == name]
        if name in REPEATABLE_OPTIONS or not same:
            groups.append(g)
        elif name in MERGED_OPTIONS:
            vals = [v for x in same + [g] for t in x[2:] for v in t.split(",")]
            same[0][2:] = [",".join(dict.fromkeys(v for v in vals if v))]
            for x in same[1:]:
                groups.remove(x)
        else:
            groups = [x for x in groups if x[0] != name] + [g]
    return [t for g in groups for t in g[1:]]


def fit_options(info, accuracy=True):
    """Combine fit options for the model (envelope-aware). accuracy=False drops --rAbsAcc/--rRelAcc, which only the
    asymptotic limit method accepts."""
    opts = list(DISCRETE_OPTIONS if info.discrete else FIT_OPTIONS)
    if not accuracy:
        for flag in ("--rAbsAcc", "--rRelAcc"):
            i = opts.index(flag)
            del opts[i:i + 2]
    return opts


def freeze_args(info, freeze=(), fix_scale=True):
    """['--freezeParameters', 'a,b'] merging the requested names with the exposure scale parameter, if the model has one
    (it is degenerate with the POI when floating, so it is always held at the value set with --setParameters)."""
    names = [n for n in (split_list(freeze)) if n]
    if info.other_pois_mode == "fix":
        names += [p for p in info.other_pois if p not in names]
    if fix_scale and info.has_scale and SCALE_PARAMETER not in names:
        names.append(SCALE_PARAMETER)
    return ["--freezeParameters", ",".join(names)] if names else []


def poi_sets(info, expect=None):
    """`--setParameters` entries of the POIs: the other POIs at 0 (fixed or floating start value, see ModelInfo), and the
    selected POI at `expect` when it is not Combine's default `r` (`--expectSignal` only sets `r`; see expect_args)."""
    sets = [f"{p}=0" for p in info.other_pois]
    if expect is not None and info.poi != "r":
        sets.append(f"{info.poi}={float(expect)!r}")
    return sets


def expect_args(info, expect):
    """['--expectSignal', value] for the default POI `r`; nothing for another POI (poi_sets sets it instead)."""
    return ["--expectSignal", repr(float(expect))] if info.poi == "r" else []


def set_args(*groups):
    """['--setParameters', 'a=1,b=2'] from strings/lists of `name=value` entries (empty: no option)."""
    items = []
    for g in groups:
        items += [t for t in (g.split(",") if isinstance(g, str) else g) if t]
    return ["--setParameters", ",".join(items)] if items else []


def split_list(value):
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return [v for v in re.split(r"[,\s]+", str(value or "")) if v]


def number_list(value):
    return [float(v) for v in split_list(value)]


def poi_args(info, r_min=None, r_max=None):
    """Range and signal-POI options; the range defaults to the POI range of the model."""
    lo, hi = info.poi_range
    args = ["--rMin", repr(float(lo if r_min is None else r_min)), "--rMax", repr(float(hi if r_max is None else r_max))]
    if len(info.pois) > 1:
        args += ["--redefineSignalPOIs", info.poi]
    return args


def channel_masks(info, channels):
    """(extra text2workspace options, `mask_<channel>=1` --setParameters entries) that exclude `channels` (a list or comma
    list) from the fit. Needs a model directory with its channel list; the workspace must be made with --channel-masks."""
    names = split_list(channels)
    if not names:
        return [], []
    if info.channels:
        unknown = [c for c in names if c not in info.channels]
        if unknown:
            raise StudyError(f"unknown channels {unknown} to mask; the model has {list(info.channels)}")
    if len(names) >= len(info.channels or names) and info.channels:
        raise StudyError("mask_channels masks every channel of the model")
    return ["--channel-masks"], [f"mask_{c}=1" for c in names]


def need_ok(r, what):
    if not r.ok:
        raise StudyError(f"{what} failed ({r.error}); see {r.log_path}\n{r.log_tail(8)}")
    return r
