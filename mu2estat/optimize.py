"""Cut optimization on the per-event trees of Mu2eEvtAna histogram files.

`optimize()` reads `Ana/Hist/trs_<set>/tree` of every sample file of a config-builder config (uproot/awkward, no event
loop), weights every entry with the tree `weight` (the fill weight of the set's histograms) times the sample
normalization of the config (`config_builder.sample_parts`: Norm-tree counts or the explicit numbers of the config;
a missing count or weight is an error, nothing is estimated), takes the signal and background samples from the
`signal` flags of the config, and searches the cuts that maximize a figure of merit (S/sqrt(B) by default, also
Asimov Z, Punzi and the inverse expected 90% CL limit, optionally with the background uncertainty of a sideband
estimate). The algorithms (greedy tightening, randomized multi-start, local refinement, random grid, even/odd train/test
split) are those of `optimize_selection_fast.C`, in the numpy core `mu2estat._optcore` (vendored from analysis-mcp, with
veto windows on array branches added).

Variables are declared by the JSON registry variable (`{"var": "trk.trkqual", ...}`) or the tree branch (`{"branch":
"trk_qual", ...}`); the alias table of Mu2eEvtAna (`selection_config.TREE_ALIASES`) links the two, and a variable
without a partner is refused, because the result is written as a `mu2eevtana.selections/1` JSON file. Array branches
(`std::vector<float>`, e.g. `trk_upstream_dts`) are vetoed in a window: no entry inside [lo, hi].

The functions here need uproot, awkward and numpy; reading the normalization needs PyROOT (through the config builder).
`selection_config.py` is imported from a Mu2eEvtAna clone (`MU2E_SELECTION_CONFIG`, `MU2EEVTANA_DIR`, or a sibling clone).
"""

import copy
import importlib.util
import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from . import _optcore as core

TYPES = ("lower", "upper", "both", "veto", "veto_window", "discrete")
FOMS = ("s_over_sqrt_b", "asimov_z", "punzi", "expected_ul")
PREDICATES = ("min", "max", "gt", "le", "eq", "ne")
_EXPR_OK = re.compile(r"^[A-Za-z0-9_+\-*/(). ]+$")
_MAX_GRID = 4000


class OptimizeError(ValueError):
    """An optimization request that cannot be carried out (bad declaration, unknown or unmapped variable, missing
    branch or normalization ...). The message says what to change."""


# ----------------------------------------------------------------------------------------------------------------------
# Mu2eEvtAna selection_config.py

def selection_config_candidates():
    """Where selection_config.py is looked for, in order: $MU2E_SELECTION_CONFIG (the file), $MU2EEVTANA_DIR/python,
    a Mu2eEvtAna clone next to this repository."""
    here = os.path.dirname(os.path.abspath(__file__))
    tail = os.path.join("python", "selection_config.py")
    paths = [os.environ.get("MU2E_SELECTION_CONFIG", "")]
    if os.environ.get("MU2EEVTANA_DIR"):
        paths.append(os.path.join(os.environ["MU2EEVTANA_DIR"], tail))
    paths += [os.path.join(here, "..", "..", "Mu2eEvtAna", tail)]
    return [os.path.normpath(p) for p in paths if p]


_SC = None


def selection_config():
    """The Mu2eEvtAna `selection_config` module (JSON selection loader, variable registry, tree alias table)."""
    global _SC
    if _SC is None:
        candidates = selection_config_candidates()
        for path in candidates:
            if os.path.isfile(path):
                spec = importlib.util.spec_from_file_location("mu2e_selection_config", path)
                mod = importlib.util.module_from_spec(spec)
                import sys
                sys.modules[spec.name] = mod           # dataclasses look the module up
                spec.loader.exec_module(mod)
                for attr in ("TREE_ALIASES", "variable_for_branch", "branch_for_variable", "find_variable", "loads"):
                    if not hasattr(mod, attr):
                        raise OptimizeError(f"{path} has no '{attr}': it is too old (needs the Mu2eEvtAna tree-alias table)")
                _SC = mod
                break
        else:
            raise OptimizeError("Mu2eEvtAna python/selection_config.py not found (tried: " + ", ".join(candidates) +
                                "); set MU2EEVTANA_DIR to a Mu2eEvtAna clone or MU2E_SELECTION_CONFIG to the file")
    return _SC


# ----------------------------------------------------------------------------------------------------------------------
# variable declarations

@dataclass
class VarSpec:
    """One declared optimization variable (see `parse_variables`)."""
    label: str                      # name of the cut variable in the results (the JSON variable, else the branch)
    var: str                        # JSON registry variable
    branch: str                     # tree branch (or the expression of branches, with `expr`)
    kind: str                       # lower | upper | both | veto | veto_window | discrete
    lo: float
    hi: float
    step: float = 0.
    side: str = "lower"             # discrete: lower | upper | both
    array: bool = False             # several values per candidate (veto_window)
    expr: bool = False              # `branch` is an expression of branches
    condition: dict = None          # {"var"|"branch", "mode": or|and, predicates...}
    cond_var: str = ""
    cond_branch: str = ""

    def cut_type(self):
        if self.array:
            return core.VWIN
        if self.kind in ("veto", "veto_window"):
            return core.VETO
        side = self.side if self.kind == "discrete" else self.kind
        return {"lower": core.LEFT, "upper": core.RIGHT, "both": core.BOTH}[side]

    def columns(self):
        """The tree branches the variable (and its condition) reads."""
        names = set(re.findall(r"[A-Za-z_]\w*", self.branch)) if self.expr else {self.branch}
        if self.condition:
            names.add(self.cond_branch)
        return names


def _resolve_names(sc, decl, where, key="var", bkey="branch"):
    """(JSON variable, tree branch) of a declaration with `var` and/or `branch`; unmapped names are refused."""
    var, branch = decl.get(key), decl.get(bkey)
    if not var and not branch:
        raise OptimizeError(f"{where}: give '{key}' (a JSON selection variable) or '{bkey}' (a tree branch)")
    if var and sc.find_variable(var) is None:
        raise OptimizeError(f"{where}: unknown selection variable '{var}' (list: python selection_config.py --variables)")
    if branch and not var:
        var = sc.variable_for_branch(branch)
        if var is None:
            related = getattr(sc, "TREE_RELATED", {}).get(branch, "")
            raise OptimizeError(f"{where}: the tree branch '{branch}' has no JSON selection variable (it is not in the alias "
                                f"table), so a cut on it could not be written to a selection file" +
                                (f" ({related})" if related else "") + ". Declare it with 'var' and an 'expr' if a variable "
                                "computes the same quantity")
    elif var and not branch:
        branch = sc.branch_for_variable(var)
        if branch is None:
            raise OptimizeError(f"{where}: the selection variable '{var}' has no tree branch of the same quantity (alias "
                                "table), so it cannot be optimized from the tree. Give 'expr' (an expression of tree "
                                "branches that equals it) or use another variable")
    elif var and branch and sc.variable_for_branch(branch) not in (None, var):
        raise OptimizeError(f"{where}: branch '{branch}' is the variable '{sc.variable_for_branch(branch)}', not '{var}'")
    return var, branch


def parse_variables(decls, branches=None):
    """List of VarSpec from the declarations: dicts {var | branch, type, range, [step], [side], [expr], [condition]}.

    * `type`: `lower` (keep x > edge), `upper` (x < edge), `both` (window), `veto` (keep x < lo or x > hi, scalar),
      `veto_window` (array branches: keep events with no entry in [lo, hi], on a grid of `step`; scalar branches: as
      `veto`), `discrete` (integer-valued, `side` lower|upper|both, edges on half integers).
    * `range`: [lo, hi] search range. `step`: grid step of an array veto window (required there).
    * `expr` (with `var`): expression of tree branches ( + - * / ) that equals the variable (e.g. `trk_nst_down + trk_nst_up`).
    * `condition`: {`var` or `branch`, `mode`: "or" (the cut only acts where the condition is false) | "and" (the
      condition must hold), predicates min/max/gt/le/eq/ne}; one-sided cuts only.
    `branches`, if given, is the list of tree branches (unknown names are an error)."""
    sc = selection_config()
    if isinstance(decls, str):
        decls = json.loads(decls)
    if isinstance(decls, dict):
        decls = [decls]
    if not decls:
        raise OptimizeError("no variables to optimize: give a list of declarations, e.g. "
                            "[{\"var\": \"trk.trkqual\", \"type\": \"lower\", \"range\": [0, 1]}]")
    out, seen = [], set()
    for k, d in enumerate(decls):
        where = f"variable {k + 1} ({d.get('var') or d.get('branch') or '?'})"
        bad = sorted(set(d) - {"var", "branch", "type", "range", "step", "side", "expr", "condition", "name"})
        if bad:
            raise OptimizeError(f"{where}: unknown key(s) {bad}")
        kind = d.get("type")
        if kind not in TYPES:
            raise OptimizeError(f"{where}: 'type' must be one of {', '.join(TYPES)} (got {kind!r})")
        rng = d.get("range")
        if not (isinstance(rng, (list, tuple)) and len(rng) == 2 and all(isinstance(x, (int, float)) for x in rng)
                and math.isfinite(rng[0]) and math.isfinite(rng[1]) and rng[0] < rng[1]):
            raise OptimizeError(f"{where}: 'range' must be [lo, hi] with lo < hi")
        expr = d.get("expr")
        if expr:
            if not d.get("var"):
                raise OptimizeError(f"{where}: 'expr' needs 'var' (the selection variable the expression equals)")
            var, _ = d["var"], None
            if sc.find_variable(var) is None:
                raise OptimizeError(f"{where}: unknown selection variable '{var}'")
            if not _EXPR_OK.match(expr):
                raise OptimizeError(f"{where}: 'expr' may only contain branch names, numbers and + - * / ( )")
            branch = expr
            names = set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", expr))
            if branches is not None and (names - set(branches)):
                raise OptimizeError(f"{where}: expression uses unknown branch(es) {sorted(names - set(branches))}")
        else:
            var, branch = _resolve_names(sc, d, where)
            if branches is not None and branch not in branches:
                raise OptimizeError(f"{where}: the tree has no branch '{branch}' (histogram files made before it was added "
                                    "need a new Mu2eEvtAna run); branches: " + ", ".join(sorted(branches)[:60]) + " ...")
        multi = bool(sc.find_variable(var).multi)
        if multi and kind != "veto_window":
            raise OptimizeError(f"{where}: '{var}' has several values per candidate; only type 'veto_window' (no entry in a "
                                "window) is supported for it")
        step = float(d.get("step", 0.) or 0.)
        if multi:
            n = (rng[1] - rng[0]) / step if step > 0 else 0
            if step <= 0 or n < 2 or n > _MAX_GRID or abs(n - round(n)) > 1e-6:
                raise OptimizeError(f"{where}: a veto window on an array variable needs a 'step' > 0 that divides the range "
                                    f"into 2 to {_MAX_GRID} cells (got step {step}, range {list(rng)})")
        spec = VarSpec(label=var, var=var, branch=branch, kind=kind, lo=float(rng[0]), hi=float(rng[1]), step=step,
                       side=d.get("side", "lower"), array=multi, expr=bool(expr))
        if kind == "discrete":
            if spec.side not in ("lower", "upper", "both"):
                raise OptimizeError(f"{where}: 'side' must be lower, upper or both")
            if rng[0] != int(rng[0]) or rng[1] != int(rng[1]):
                raise OptimizeError(f"{where}: a discrete variable needs integer range limits")
        cond = d.get("condition")
        if cond:
            if kind in ("both", "veto", "veto_window") or multi or (kind == "discrete" and spec.side == "both"):
                raise OptimizeError(f"{where}: conditions are supported for one-sided cuts (lower, upper, discrete lower/upper)")
            cvar, cbranch = _resolve_names(sc, cond, where + " condition")
            if branches is not None and cbranch not in branches:
                raise OptimizeError(f"{where}: the condition's branch '{cbranch}' is not in the tree")
            if sc.find_variable(cvar).multi:
                raise OptimizeError(f"{where}: the condition variable '{cvar}' has several values per candidate")
            mode = cond.get("mode", "or")
            preds = {k: v for k, v in cond.items() if k in PREDICATES}
            extra = set(cond) - set(PREDICATES) - {"var", "branch", "mode"}
            if mode not in ("or", "and") or not preds or extra:
                raise OptimizeError(f"{where}: condition needs 'mode' or|and and at least one of {PREDICATES} (got {dict(cond)})")
            spec.condition, spec.cond_var, spec.cond_branch = dict(preds, mode=mode), cvar, cbranch
        spec.label = d.get("name") or var
        if spec.label in seen:
            raise OptimizeError(f"{where}: '{spec.label}' is declared twice (give distinct 'name's for two cuts on one variable)")
        seen.add(spec.label)
        out.append(spec)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# figures of merit

def make_fom(name="s_over_sqrt_b", sideband_extrap=None):
    """The figure of merit `f(s, b)`. With `sideband_extrap` (k), the background yield b is `B + i N_sideband` and the
    background entering the FoM is B (1 + rel^2 B), rel = k / sqrt(max(N_sideband, 1)) (the legacy sideband uncertainty)."""
    if name not in FOMS:
        raise OptimizeError(f"fom must be one of {', '.join(FOMS)} (got {name!r})")
    base = core.FOM_FUNCTIONS[name]
    if sideband_extrap is None:
        return base
    k = float(sideband_extrap)

    def fom(s, b):
        b = complex(b)
        n = max(b.imag, 1.)
        rel = k / math.sqrt(n)
        return base(s, b.real * (1. + rel * rel * b.real))
    return fom


# ----------------------------------------------------------------------------------------------------------------------
# data

@dataclass
class Dataset:
    """Events of all samples with their weights: `events` (core.Events), `sample` (index into `names` per event),
    `names`, `roles` ({name: signal|background|flat|sideband...}), `specs` (the VarSpecs) and the notes/warnings of loading."""
    events: object
    sample: object
    names: list
    signal: dict
    specs: list
    info: dict = field(default_factory=dict)


def _norm_parts(config, overrides, samples=None):
    """({sample: [(file path, weight)]}, signal flags, config, hist_dir, normalization details) of the enabled samples."""
    from . import config_builder
    try:
        cfg = config_builder.load_config(config)
        ov = config_builder.parse_overrides(cfg, dict(overrides or {}))
        hist_dir = ov["hist_dir"] if ov["hist_dir"] is not None else cfg.get("hist_dir", "")
        hist_dir = os.path.expandvars(os.path.expanduser(hist_dir)) if hist_dir else ""
        if any("input" in s and s.get("enabled", True) for s in cfg["samples"]):
            raise OptimizeError("samples that take their files from the step inputs ('input') are not supported: give them 'files'")
        enabled, parts, details = config_builder.sample_parts(cfg, ov, hist_dir)
    except config_builder.ConfigError as e:
        raise OptimizeError(str(e)) from None
    flags = {s["name"]: bool(s.get("signal", False)) for s in cfg["samples"]}
    names = [n for n in parts if (samples is None or n in samples)]
    if samples:
        unknown = sorted(set(samples) - set(parts))
        if unknown:
            raise OptimizeError(f"samples {unknown} are not enabled samples of the config (enabled: {', '.join(parts)})")
    return ({n: [(f.path, w) for f, w in parts[n]] for n in names}, flags, cfg, hist_dir, details)


def default_set_and_window(cfg, set_id=None):
    """(set, [lo, hi]) from the config's channels: the set of the `trk_<set>/obs` histogram and the observable range;
    `set_id` selects the channel when the channels use several sets."""
    found = {}
    for ch in cfg.get("channels", []):
        m = re.match(r"trk_(\d+)/", str(ch.get("hist", "")))
        if m and "observable" in ch:
            found.setdefault(m.group(1), [ch["observable"]["lo"], ch["observable"]["hi"]])
    if set_id is not None:
        return str(set_id), found.get(str(set_id))
    if len(found) == 1:
        s = next(iter(found))
        return s, found[s]
    raise OptimizeError("cannot tell the selection set from the config (" +
                        (f"channels use sets {sorted(found)}" if found else "no channel reads a trk_<set>/obs histogram") +
                        "): pass `set`")


def _tree_arrays(path, set_id, columns, observable):
    """(awkward record array of `columns` + weight + event [+ observable]) of Ana/Hist/trs_<set>/tree of one file."""
    import uproot
    try:
        f = uproot.open(path)
    except Exception as e:                                           # noqa: BLE001
        raise OptimizeError(f"cannot open {path}: {e}") from None
    key = f"Ana/Hist/trs_{set_id}/tree"
    if key not in f:
        raise OptimizeError(f"{path}: no {key} (the set was not filled with trees: add 'trs' to its hists)")
    tree = f[key]
    have = set(tree.keys())
    need = set(columns) | {"weight", "event", observable}
    miss = sorted(need - have)
    if miss:
        raise OptimizeError(f"{path}: trs_{set_id}/tree has no branch(es) {miss} (files made before the branch existed need a "
                            f"new Mu2eEvtAna run); the tree has {len(have)} branches")
    return tree.arrays(sorted(need), library="ak"), tree.num_entries


def _eval_expr(expr, arrays):
    ns = {n: np.asarray(arrays[n], dtype=np.float64) for n in set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", expr))}
    return eval(compile(expr, "<expr>", "eval"), {"__builtins__": {}}, ns)        # noqa: S307 (validated by _EXPR_OK)


def _predicate(x, preds):
    m = np.ones(len(x), dtype=bool)
    for k, v in preds.items():
        if k == "min":
            m &= x >= v
        elif k == "max":
            m &= x < v
        elif k == "gt":
            m &= x > v
        elif k == "le":
            m &= x <= v
        elif k == "eq":
            m &= x == v
        elif k == "ne":
            m &= x != v
    return m


def load_dataset(config, specs, set_id=None, window=None, observable="trk_p", overrides=None, samples=None,
                 flat_samples=(), flat_window=None, sidebands=None, sideband_extrap=None):
    """Read the trees of the config's samples into a Dataset (see the module docstring).

    `window` [lo, hi]: the signal region on `observable` (default: the observable range of the config's channel).
    `flat_samples` / `flat_window`: samples approximated as flat in the observable, taken over the wider `flat_window`
    and scaled by the window width ratio. `sidebands` ([[lo, hi], ...], with `sideband_extrap`): the background events in
    the sidebands carry sideband weights (for the background uncertainty of the figure of merit)."""
    import awkward as ak
    parts, flags, cfg, hist_dir, details = _norm_parts(config, overrides, samples)
    set_id, cfg_window = default_set_and_window(cfg, set_id)
    window = list(window) if window else cfg_window
    if not window or len(window) != 2 or not window[0] < window[1]:
        raise OptimizeError("no signal-region window: pass window=[lo, hi] (the config has no channel for this set)")
    flat_samples = list(flat_samples or [])
    if flat_samples and not flat_window:
        raise OptimizeError("flat_samples needs flat_window=[lo, hi]")
    if flat_window and not (len(flat_window) == 2 and flat_window[0] <= window[0] and flat_window[1] >= window[1]):
        raise OptimizeError("flat_window must contain the signal window")
    unknown = sorted(set(flat_samples) - set(parts))
    if unknown:
        raise OptimizeError(f"flat_samples {unknown} are not samples of the config")
    sidebands = [list(s) for s in (sidebands or [])]
    if sidebands and sideband_extrap is None:
        raise OptimizeError("sidebands need sideband_extrap (the extrapolation factor of the background uncertainty, "
                            "sigma_B/B = extrap / sqrt(N_sideband)): it comes from the background model, there is no default")
    for lo, hi in sidebands:
        if not lo < hi:
            raise OptimizeError("a sideband needs lo < hi")
    if not any(flags[n] for n in parts):
        raise OptimizeError("no signal sample: the config's samples have no 'signal': true among those used")
    if all(flags[n] for n in parts):
        raise OptimizeError("no background sample among the samples used")

    columns = set()
    for sp in specs:
        columns |= sp.columns()
    wlo, whi = window
    chunks = {k: [] for k in ("w_sig", "w_bkg", "w_side", "event", "sample")}
    vals = {sp.label: [] for sp in specs if not sp.array}
    arrs = {sp.label: [] for sp in specs if sp.array}
    info = dict(set=set_id, window=window, observable=observable, samples={}, warnings=[])
    names = list(parts)
    for isamp, name in enumerate(names):
        signal = flags[name]
        for path, fw in parts[name]:
            a, n_entries = _tree_arrays(path, set_id, columns, observable)
            x = np.asarray(a[observable], dtype=np.float64)
            w = np.asarray(a["weight"], dtype=np.float64) * fw
            in_sr = (x >= wlo) & (x <= whi)
            w_sig = np.zeros(len(x))
            w_bkg = np.zeros(len(x))
            w_side = np.zeros(len(x))
            if signal:
                w_sig = np.where(in_sr, w, 0.)
                keep = in_sr
            else:
                if name in flat_samples:
                    in_flat = (x >= flat_window[0]) & (x <= flat_window[1])
                    w_bkg = np.where(in_flat, w * (whi - wlo) / (flat_window[1] - flat_window[0]), 0.)
                    keep = in_flat
                else:
                    w_bkg = np.where(in_sr, w, 0.)
                    keep = in_sr.copy()
                if sidebands:
                    in_side = np.zeros(len(x), dtype=bool)
                    for lo, hi in sidebands:
                        in_side |= (x >= lo) & (x <= hi)
                    in_side &= ~in_sr
                    w_side = np.where(in_side, w, 0.)
                    keep = keep | in_side
            ev = np.asarray(a["event"], dtype=np.int64)
            for sp in specs:
                if sp.array:
                    col = a[sp.branch]
                    if col.ndim < 2 or "var" not in str(ak.type(col)):
                        raise OptimizeError(f"{path}: branch {sp.branch} is not an array branch")
                    arrs[sp.label].append(col[keep])
                    continue
                v = _eval_expr(sp.branch, a) if sp.expr else np.asarray(a[sp.branch], dtype=np.float64)
                v = np.asarray(v, dtype=np.float64).copy()
                if sp.condition:
                    cv = np.asarray(a[sp.cond_branch], dtype=np.float64)
                    c = _predicate(cv, {k: val for k, val in sp.condition.items() if k != "mode"})
                    if sp.condition["mode"] == "or":      # (cond || cut): events where cond holds always pass: a value
                        # beyond the search range on the passing side of the one-sided cut
                        v[c] = sp.lo - 1. if sp.cut_type() == core.RIGHT else sp.hi + 1.
                    else:                                  # (cond && cut): events where cond fails never pass
                        v[~c] = np.nan
                vals[sp.label].append(v[keep])
            chunks["w_sig"].append(w_sig[keep])
            chunks["w_bkg"].append(w_bkg[keep])
            chunks["w_side"].append(w_side[keep])
            chunks["event"].append(ev[keep])
            chunks["sample"].append(np.full(int(keep.sum()), isamp))
            s = info["samples"].setdefault(name, dict(signal=signal, entries=0, kept=0, sum_weights=0., flat=name in flat_samples))
            s["entries"] += int(n_entries)
            s["kept"] += int(keep.sum())
            s["sum_weights"] += float(w_sig.sum() + w_bkg.sum())
    cat = {k: np.concatenate(v) if v else np.zeros(0) for k, v in chunks.items()}
    ev = core.Events(w_sig=cat["w_sig"], event_numbers=cat["event"])
    ev.w_bkg = cat["w_bkg"] + 1j * cat["w_side"] if sidebands else cat["w_bkg"]
    for sp in specs:
        if sp.array:
            col = ak.concatenate(arrs[sp.label]) if arrs[sp.label] else ak.Array([])
            counts = ak.to_numpy(ak.num(col, axis=1)).astype(np.int64)
            evi = np.repeat(np.arange(len(counts)), counts)
            ev.arrays[sp.label] = (evi, np.asarray(ak.to_numpy(ak.flatten(col, axis=1)), dtype=np.float64))
        else:
            ev.vals[sp.label] = np.concatenate(vals[sp.label])
    ev.prepare()
    if ev.size == 0 or float(ev.w_sig.sum()) <= 0.:
        raise OptimizeError(f"no signal weight in the window {window} of set {set_id}")
    info["normalization"] = {k: dict(v) for k, v in details.items()}
    return Dataset(ev, cat["sample"], names, {n: flags[n] for n in names}, list(specs), info)


# ----------------------------------------------------------------------------------------------------------------------
# optimization

def make_cuts(specs):
    """core.CutVar list of the declared variables (all unapplied)."""
    cuts = []
    for sp in specs:
        ct = sp.cut_type()
        if sp.array:
            cv = core.CutVar(sp.label, sp.lo, sp.hi, cut_type=core.VWIN, step=sp.step)
        elif sp.kind == "discrete":
            cv = core.make_discrete(sp.label, int(sp.lo), int(sp.hi), cut_type=ct)
        else:
            cv = core.CutVar(sp.label, sp.lo, sp.hi, cut_type=ct)
        cv.applied = False
        cuts.append(cv)
    return cuts


def _cut_summary(cuts, specs):
    out = []
    for cv, sp in zip(cuts, specs):
        if not cv.applied:
            continue
        d = dict(name=sp.label, var=sp.var, branch=sp.branch, type=sp.kind, cut_type=cv.cut_type)
        if cv.cut_type in (core.LEFT, core.BOTH):
            d["lo"] = cv.cut_lo
        if cv.cut_type in (core.RIGHT, core.BOTH):
            d["hi"] = cv.cut_hi
        if cv.cut_type in (core.VETO, core.VWIN):
            d["lo"], d["hi"] = cv.cut_lo, cv.cut_hi
        if sp.condition:
            d["condition"] = dict(sp.condition, var=sp.cond_var, branch=sp.cond_branch)
        out.append(d)
    return out


def _num(x):
    """JSON/C++ literal of a float (full precision)."""
    return repr(float(x))


def cut_leaf(c):
    """The JSON cut (a dict) of one applied cut dict of `_cut_summary`."""
    v = c["var"]
    t = c["cut_type"]
    if t == core.LEFT:
        leaf = {"var": v, "gt": c["lo"]}
    elif t == core.RIGHT:
        leaf = {"var": v, "max": c["hi"]}
    elif t == core.BOTH:
        leaf = {"var": v, "gt": c["lo"], "max": c["hi"]}
    elif t == core.VETO:
        leaf = {"any": [{"var": v, "max": c["lo"]}, {"var": v, "gt": c["hi"]}]}
    else:
        leaf = {"var": v, "quant": "none", "min": c["lo"], "le": c["hi"]}
    cond = c.get("condition")
    if cond:
        cl = {"var": cond["var"], **{k: val for k, val in cond.items() if k in PREDICATES}}
        leaf = {"any" if cond["mode"] == "or" else "all": [cl, leaf]}
    return leaf


def cut_cpp(c):
    """The C++ expression (RDataFrame/TTreeFormula syntax of the refill cut) of one applied cut dict."""
    b, t = c["branch"], c["cut_type"]
    if re.search(r"[^\w.]", b):
        b = f"({b})"
    if t == core.LEFT:
        e = f"{b} > {_num(c['lo'])}"
    elif t == core.RIGHT:
        e = f"{b} < {_num(c['hi'])}"
    elif t == core.BOTH:
        e = f"{b} > {_num(c['lo'])} && {b} < {_num(c['hi'])}"
    elif t == core.VETO:
        e = f"({b} < {_num(c['lo'])} || {b} > {_num(c['hi'])})"
    else:
        e = f"Sum({b} >= {_num(c['lo'])} && {b} <= {_num(c['hi'])}) == 0"
    cond = c.get("condition")
    if cond:
        cb = cond["branch"]
        parts = []
        for k, sym in (("min", ">="), ("max", "<"), ("gt", ">"), ("le", "<="), ("eq", "=="), ("ne", "!=")):
            if k in cond:
                parts.append(f"{cb} {sym} {_num(cond[k])}")
        cexpr = "(" + " && ".join(parts) + ")"
        e = f"({cexpr} {'||' if cond['mode'] == 'or' else '&&'} ({e}))"
    return f"({e})"


def cpp_selection(cuts_summary):
    """The C++ cut string of an optimized selection ('1' if no cut is applied)."""
    parts = [cut_cpp(c) for c in cuts_summary]
    return " && ".join(parts) if parts else "1"


def _sample_yields(ds, mask):
    """{sample: {S|B, B_side}} of the events passing `mask` (the weights as loaded, not doubled by the split)."""
    out = {}
    ev = ds.events
    for i, n in enumerate(ds.names):
        m = mask & (ds.sample == i)
        if ds.signal[n]:
            out[n] = float(ev.w_sig[m].sum())
        else:
            out[n] = float(np.real(ev.w_bkg[m]).sum())
    return out


def _yields(cuts, events):
    s, b = core.evaluate_yields(cuts, events)
    return float(s), b


def optimize(dataset, fom="s_over_sqrt_b", sideband_extrap=None, step=0.01, end_eff=0.3, n_random=5, n_grid=0, split=True,
             top_n=5, seeds=None, seed=90):
    """Optimize the cuts of the Dataset. Returns a dict with `candidates` (ranked by the test-half FoM with a split,
    else by the training FoM; each with cuts, FoMs, yields, per-sample yields, JSON/C++ forms of the cuts), `baseline`
    (no cuts), `grid` (the random grid points, if n_grid > 0) and settings. Raises OptimizeError."""
    specs, events = dataset.specs, dataset.events
    f = make_fom(fom, sideband_extrap)
    cuts = make_cuts(specs)
    if split:
        train, test = events.split()
        if train.size == 0 or test.size == 0:
            raise OptimizeError("the even/odd event split leaves an empty half")
    else:
        train = test = events
    seed_sets = []
    for sd in (seeds or []):
        c = copy.deepcopy(cuts)
        for cv, sp in zip(c, specs):
            if sp.label in sd:
                lo, hi = sd[sp.label]
                if cv.cut_type != core.RIGHT:
                    cv.cut_lo = lo
                if cv.cut_type != core.LEFT:
                    cv.cut_hi = hi
                cv.applied = True
        unknown = set(sd) - {sp.label for sp in specs}
        if unknown:
            raise OptimizeError(f"seed names unknown variable(s) {sorted(unknown)}")
        seed_sets.append(c)
    res = core.multi_start_optimize(cuts, train, step, end_eff, f, seeds=seed_sets, n_random=n_random)
    base_s, base_b = _yields(cuts, events)
    baseline = dict(s=base_s, b=_b(base_b), fom=f(base_s, base_b))
    if res["best"] is None:
        raise OptimizeError("the greedy path found no cut that reduces the signal: check the variable ranges and the step")
    # candidates: every refined start and every point of the greedy path's best, deduplicated
    pool = {}
    for entry in res["starts"]:
        sel = entry["refined"]
        key = json.dumps(_cut_summary(sel.cuts, specs), sort_keys=True)
        pool.setdefault(key, (sel.cuts, entry["name"]))
    ranked = []
    for key, (cs, start) in pool.items():
        s_tr, b_tr = _yields(cs, train)
        s_te, b_te = _yields(cs, test)
        mask = core.pass_mask(cs, events)
        s_all = float(events.w_sig[mask].sum())
        b_all = core._yield(events.w_bkg[mask])
        cuts_s = _cut_summary(cs, specs)
        ranked.append(dict(
            start=start, cuts=cuts_s, fom_train=f(s_tr, b_tr), fom_test=f(s_te, b_te), fom_full=f(s_all, b_all),
            s_train=s_tr, b_train=_b(b_tr), s_test=s_te, b_test=_b(b_te), s=s_all, b=_b(b_all),
            eff=s_all / base_s if base_s else 0., yields=_sample_yields(dataset, mask),
            n_side=float(np.imag(b_all)) if np.iscomplexobj(events.w_bkg) else None,
            json_cuts=[cut_leaf(c) for c in cuts_s], cpp=cpp_selection(cuts_s), mask_events=int(mask.sum())))
    ranked.sort(key=lambda c: c["fom_test" if split else "fom_train"], reverse=True)
    for i, c in enumerate(ranked, 1):
        c["rank"] = i
    out = dict(candidates=ranked[:max(1, int(top_n))], n_candidates=len(ranked), baseline=baseline, split=bool(split),
               fom=fom, step=step, end_eff=end_eff, n_random=n_random, rank_by="fom_test" if split else "fom_train",
               greedy_steps=len(res["greedy_path"]))
    if n_grid:
        g = core.random_grid_search(cuts, train, int(n_grid), f, rng=np.random.default_rng(seed))
        g = sorted(g, key=lambda r: r["fom"], reverse=True)[:2000]
        out["grid"] = [{k: r[k] for k in ("eff", "rejection", "fom", "n_sig", "n_bkg")} for r in g]
    return out


_b = core._re


# ----------------------------------------------------------------------------------------------------------------------
# JSON selection output and evaluation

def selection_json(candidates, first_id, name_prefix="opt", base=None, base_set=None, hists=("trk", "trs")):
    """A `mu2eevtana.selections/1` dict with one set per candidate (ids first_id, first_id+1, ...), validated by
    Mu2eEvtAna's loader. `base` (a selection file path or dict) and `base_set` (its set id or name): the cuts of that set
    come first in every set (the trees hold the candidates that already passed the built-in selection of the set that was
    optimized; a JSON set must repeat it). Without `base`, the sets hold only the optimized cuts."""
    sc = selection_config()
    cuts, set_cuts = {}, []
    if base is not None:
        if isinstance(base, str):
            with open(base) as fh:
                data = json.load(fh)
        else:
            data = copy.deepcopy(base)
        cfg = sc.loads(json.dumps(data), source=str(base) if isinstance(base, str) else "<base>")
        if base_set is None:
            raise OptimizeError("base_selections needs base_set (the id or name of the set whose cuts form the baseline)")
        chosen = [s for s in data.get("sets", []) if str(s.get("id")) == str(base_set) or s.get("name") == base_set]
        if not chosen:
            raise OptimizeError(f"set {base_set!r} is not in the base selections")
        cuts.update(data.get("cuts", {}))
        set_cuts = list(chosen[0]["cuts"])
    sets = []
    for k, c in enumerate(candidates):
        names = list(set_cuts)
        for i, leaf in enumerate(c["json_cuts"]):
            nm = f"{name_prefix}{k + 1}_{i + 1}_{re.sub(r'[^A-Za-z0-9]+', '_', c['cuts'][i]['name'])}"
            if nm in cuts:
                raise OptimizeError(f"cut name {nm} clashes with a cut of the base selections: change name_prefix")
            cuts[nm] = leaf
            names.append(nm)
        sets.append({"id": int(first_id) + k, "name": f"{name_prefix}{k + 1}", "cuts": names, "hists": list(hists)})
    doc = {"schema": sc.SCHEMA, "cuts": cuts, "sets": sets}
    try:
        sc.loads(json.dumps(doc), source="<optimizer output>")
    except sc.SelectionConfigError as e:
        raise OptimizeError(f"the selection file written by the optimizer is not valid: {e}") from None
    return doc


def selection_mask(doc, set_id, arrays):
    """Boolean numpy mask of the tree entries that pass the cuts of set `set_id` (id or name) of the selection dict `doc`,
    evaluated on `arrays` (dict {tree branch: numpy or awkward array}) through the alias table. Regions are not evaluated.
    Variables without a tree branch are an error."""
    import awkward as ak
    sc = selection_config()
    sets = [s for s in doc["sets"] if str(s["id"]) == str(set_id) or s.get("name") == set_id]
    if not sets:
        raise OptimizeError(f"set {set_id!r} not found")
    named = doc.get("cuts", {})
    n = len(next(iter(arrays.values())))

    def leaf(c):
        branch = sc.branch_for_variable(c["var"])
        if branch is None or branch not in arrays:
            raise OptimizeError(f"variable {c['var']} has no tree branch in the given arrays")
        x = arrays[branch]
        multi = "quant" in c
        a = x if multi else np.asarray(x, dtype=np.float64)
        if multi:
            a = ak.values_astype(x, "float64")
        if c.get("abs"):
            a = abs(a)
        m = np.isfinite(a)                                   # values that are not finite never pass
        for k, v in c.items():
            if k in ("var", "quant", "abs"):
                continue
            if k == "min":
                m = m & (a >= v)
            elif k == "max":
                m = m & (a < v)
            elif k == "gt":
                m = m & (a > v)
            elif k == "le":
                m = m & (a <= v)
            elif k == "eq":
                m = m & (a == v)
            elif k == "ne":
                m = m & (a != v)
            elif k == "outside":
                m = m & ((a < v[0]) | (a >= v[1]))
            elif k == "in":
                m = m & np.isin(a, v)
            else:
                raise OptimizeError(f"predicate {k!r} not supported by selection_mask")
        if multi:
            q = c["quant"]
            fn = {"any": ak.any, "all": ak.all}[q if q != "none" else "any"]
            r = np.asarray(fn(m, axis=1))
            return ~r if q == "none" else r
        return np.asarray(m)

    def ev(c):
        if isinstance(c, str):
            return ev(named[c])
        if "all" in c:
            return np.logical_and.reduce([ev(x) for x in c["all"]]) if c["all"] else np.ones(n, bool)
        if "any" in c:
            return np.logical_or.reduce([ev(x) for x in c["any"]]) if c["any"] else np.zeros(n, bool)
        if "not" in c:
            return ~ev(c["not"])
        return leaf(c)

    mask = np.ones(n, dtype=bool)
    for c in sets[0]["cuts"]:
        mask &= ev(c)
    return mask
