"""A generic, config-driven model builder: a JSON file describes the channels, samples and uncertainties and this module
turns it into a Combine model, so an ordinary analysis needs no hand-written builder.

    python -m mu2estat run limits --builder mu2estat.config_builder --out OUT \
        --build-param config=examples/config_builder_example.json --build-param scale.cosmics=1.2

    python -m mu2estat.config_builder --validate cfg.json [key=value ...]     # no ROOT files needed

Selections and cuts live in the Mu2eEvtAna JSON; this module only reads the histograms and Norm trees of the Mu2eEvtAna
files. Every normalization number comes from the config or an override: nothing has a default physics value, and a
missing N(generated) or livetime fails (nothing is estimated). The schema, the overrides and the semantics are
documented in docs/config_builder.md; `SCHEMA` names the version.
"""

import fnmatch
import json
import math
import os
import re
import sys
from urllib.parse import unquote, urlparse

SCHEMA = "mu2estat.config_builder/1"
SCALE_PARAMETER = "yieldScale"      # the rate parameter the livetime_scan task scans (same as studies._common.SCALE_PARAMETER)

# flat override families: prefix -> what the suffix names
SAMPLE_OVERRIDES = ("scale", "exposure", "npot", "rate", "expected", "enable")
GLOBAL_OVERRIDES = ("config", "hist_dir", "signal_scale", "livetime_scale", "mc_stats", "plots", "inputs_param", "allow_unused_inputs")
DEFAULT_INPUTS_PARAM = "hist_files"
WINDOW_OVERRIDES = ("window_lo", "window_hi", "bin_width")      # optionally with a channel suffix: window_lo.sr

# DEFAULTS tell the Mu2eStat CLI how to coerce the string parameters of the fixed names; the dotted overrides
# (scale.<sample>, ...) are coerced here.
DEFAULTS = dict(config="", hist_dir="", signal_scale=1., livetime_scale=1., window_lo=None, window_hi=None,
                bin_width=None, mc_stats=None, plots=None, inputs_param="", allow_unused_inputs=None)

_NAME = re.compile(r"^[A-Za-z0-9_]+$")


class ConfigError(ValueError):
    """The config or an override is invalid; the message names the key path."""


#-----------------------------------------------------------------------------------------------------------------------
# Schema checking (no ROOT needed)

class _Checker:
    def __init__(self):
        self.problems = []

    def error(self, path, msg):
        self.problems.append(f"{path}: {msg}" if path else msg)

    def keys(self, obj, path, required=(), optional=()):
        if not isinstance(obj, dict):
            self.error(path, f"expected an object, got {type(obj).__name__}")
            return False
        for k in obj:
            if k not in required and k not in optional:
                self.error(f"{path}.{k}" if path else k, "unknown key (allowed: "
                           f"{', '.join(sorted(set(required) | set(optional)))})")
        ok = True
        for k in required:
            if k not in obj:
                self.error(f"{path}.{k}" if path else k, "required key is missing")
                ok = False
        return ok

    def number(self, v, path, positive=False, nonneg=False):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            self.error(path, f"expected a number, got {v!r}")
            return False
        if positive and v <= 0:
            self.error(path, f"must be positive, got {v}")
            return False
        if nonneg and v < 0:
            self.error(path, f"must be >= 0, got {v}")
            return False
        return True

    def string(self, v, path, name=False):
        if not isinstance(v, str) or not v:
            self.error(path, f"expected a non-empty string, got {v!r}")
            return False
        if name and not _NAME.match(v):
            self.error(path, f"name {v!r}: use letters, digits and underscores")
            return False
        return True

    def strings(self, v, path, allow_star=False):
        """A list of names/patterns, or '*' (if allowed), or a single string."""
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v):
            self.error(path, "expected a non-empty list of strings")
            return False
        return True

    def boolean(self, v, path):
        if not isinstance(v, bool):
            self.error(path, f"expected true or false, got {v!r}")
            return False
        return True


def _as_list(v):
    return [v] if isinstance(v, str) else v


def validate_config(cfg):
    """Check the schema, types and cross references of a loaded config (a dict). Returns the list of problems (empty if
    valid); each names the key path. Reads no files."""
    c = _Checker()
    if not c.keys(cfg, "", required=("schema", "name", "channels", "samples"),
                  optional=("hist_dir", "poi", "uncertainties", "rate_params", "description", "inputs_param",
                            "allow_unused_inputs")):
        return c.problems
    if cfg["schema"] != SCHEMA:
        c.error("schema", f"unsupported schema {cfg['schema']!r}, expected {SCHEMA!r}")
    c.string(cfg["name"], "name", name=True)
    if "hist_dir" in cfg and not isinstance(cfg["hist_dir"], str):
        c.error("hist_dir", "expected a string")
    if "inputs_param" in cfg:
        c.string(cfg["inputs_param"], "inputs_param", name=True)
    if "allow_unused_inputs" in cfg:
        c.boolean(cfg["allow_unused_inputs"], "allow_unused_inputs")
    if "description" in cfg and not isinstance(cfg["description"], str):
        c.error("description", "expected a string")
    if "poi" in cfg:
        p = cfg["poi"]
        if c.keys(p, "poi", optional=("range", "reference")):
            if "range" in p:
                r = p["range"]
                if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, (int, float)) for x in r)
                        and r[0] < r[1]):
                    c.error("poi.range", "expected [lo, hi] with lo < hi")
            if "reference" in p:
                ref = p["reference"]
                if c.keys(ref, "poi.reference", required=("value",), optional=("label",)):
                    c.number(ref["value"], "poi.reference.value", positive=True)
                    if "label" in ref:
                        c.string(ref["label"], "poi.reference.label")

    samples = {}
    if not isinstance(cfg["samples"], list) or not cfg["samples"]:
        c.error("samples", "expected a non-empty list")
    else:
        for i, s in enumerate(cfg["samples"]):
            path = f"samples[{s['name'] if isinstance(s, dict) and isinstance(s.get('name'), str) else i}]"
            if not c.keys(s, path, required=("name", "normalization"),
                          optional=("files", "input", "signal", "enabled", "scale", "title", "files_mode")):
                continue
            if ("files" in s) == ("input" in s):
                c.error(path, "give exactly one of 'files' (file names) and 'input' (a pattern for the step's input files)")
                continue
            if not c.string(s["name"], f"{path}.name", name=True):
                continue
            if s["name"] in samples:
                c.error(path, "duplicate sample name")
            samples[s["name"]] = s
            if "files" in s:
                c.strings(s["files"], f"{path}.files")
            else:
                c.string(s["input"], f"{path}.input")
            for k in ("signal", "enabled"):
                if k in s:
                    c.boolean(s[k], f"{path}.{k}")
            if "scale" in s:
                c.number(s["scale"], f"{path}.scale", nonneg=True)
            if "title" in s:
                c.string(s["title"], f"{path}.title")
            if "files_mode" in s and s["files_mode"] not in ("pooled", "parts"):
                c.error(f"{path}.files_mode", "use 'pooled' or 'parts'")
            n = s["normalization"]
            if not c.keys(n, f"{path}.normalization", required=("method",),
                          optional=("npot", "rate", "exposure", "events")):
                continue
            need = {"ngen": ("npot", "rate"), "livetime": ("exposure",), "expected": ("events",)}
            m = n["method"]
            if m not in need:
                c.error(f"{path}.normalization.method", f"unknown method {m!r}, use ngen, livetime or expected")
                continue
            for k in n:
                if k != "method" and k not in need[m]:
                    c.error(f"{path}.normalization.{k}", f"not used by method '{m}' (it takes {', '.join(need[m])})")
            for k in need[m]:
                if k not in n:
                    c.error(f"{path}.normalization.{k}", f"required by method '{m}'")
                else:
                    c.number(n[k], f"{path}.normalization.{k}", positive=True)
            if m == "expected" and "files" in s and isinstance(_as_list(s["files"]), list) and len(_as_list(s["files"])) != 1:
                c.error(f"{path}.files", "method 'expected' needs exactly one file")

    channels = {}
    if not isinstance(cfg["channels"], list) or not cfg["channels"]:
        c.error("channels", "expected a non-empty list")
    else:
        for i, ch in enumerate(cfg["channels"]):
            path = f"channels[{ch['name'] if isinstance(ch, dict) and isinstance(ch.get('name'), str) else i}]"
            if not c.keys(ch, path, required=("name", "observable", "hist", "processes"),
                          optional=("title", "fixed_window")):
                continue
            if not c.string(ch["name"], f"{path}.name", name=True):
                continue
            if ch["name"] in channels:
                c.error(path, "duplicate channel name")
            channels[ch["name"]] = ch
            c.string(ch["hist"], f"{path}.hist")
            if "fixed_window" in ch:
                c.boolean(ch["fixed_window"], f"{path}.fixed_window")
            if "title" in ch:
                c.string(ch["title"], f"{path}.title")
            o = ch["observable"]
            if c.keys(o, f"{path}.observable", required=("name", "lo", "hi", "bin_width"), optional=("title",)):
                c.string(o["name"], f"{path}.observable.name", name=True)
                if all(c.number(o[k], f"{path}.observable.{k}") for k in ("lo", "hi", "bin_width")):
                    if o["hi"] <= o["lo"]:
                        c.error(f"{path}.observable", "hi must exceed lo")
                    c.number(o["bin_width"], f"{path}.observable.bin_width", positive=True)
                if "title" in o:
                    c.string(o["title"], f"{path}.observable.title")
            procs = ch["processes"]
            if not isinstance(procs, list) or not procs:
                c.error(f"{path}.processes", "expected a non-empty list")
                continue
            seen = set()
            for j, p in enumerate(procs):
                pp = f"{path}.processes[{j}]"
                if not c.keys(p, pp, required=("sample",), optional=("name", "hist", "variations")):
                    continue
                if p["sample"] not in samples:
                    c.error(f"{pp}.sample", f"unknown sample {p['sample']!r} (defined: {', '.join(samples) or 'none'})")
                pname = p.get("name", p["sample"])
                if not c.string(pname, f"{pp}.name", name=True):
                    continue
                if pname in seen:
                    c.error(pp, f"duplicate process name {pname!r} in the channel")
                seen.add(pname)
                if "hist" in p:
                    c.string(p["hist"], f"{pp}.hist")
                vnames = set()
                for k, v in enumerate(p.get("variations", [])):
                    vp = f"{pp}.variations[{k}]"
                    if not c.keys(v, vp, required=("name",), optional=("systematic", "set", "hist", "up", "down",
                                                                         "mode")):
                        continue
                    c.string(v["name"], f"{vp}.name", name=True)
                    if v["name"] in vnames:
                        c.error(vp, f"duplicate variation {v['name']!r}")
                    vnames.add(v["name"])
                    by_sys = "systematic" in v
                    by_path = "up" in v or "down" in v
                    if by_sys == by_path:
                        c.error(vp, "give either systematic+set (a Mu2eEvtAna systematic) or up+down (histogram paths)")
                    elif by_sys:
                        c.string(v["systematic"], f"{vp}.systematic")
                        if "set" not in v:
                            c.error(f"{vp}.set", "required with 'systematic'")
                        elif isinstance(v["set"], bool) or not isinstance(v["set"], (int, str)):
                            c.error(f"{vp}.set", "expected the selection set number")
                    else:
                        if "up" not in v or "down" not in v:
                            c.error(vp, "give both up and down")
                        for k2 in ("up", "down"):
                            if k2 in v:
                                c.string(v[k2], f"{vp}.{k2}")
                        for k2 in ("set", "hist"):
                            if k2 in v:
                                c.error(f"{vp}.{k2}", "only used with 'systematic'")
                    if "mode" in v and not isinstance(v["mode"], str):
                        c.error(f"{vp}.mode", "expected a string")

    obs_seen = {}
    for ch in channels.values():
        o = ch.get("observable")
        if isinstance(o, dict) and all(k in o for k in ("name", "lo", "hi", "bin_width")):
            key = (o["lo"], o["hi"], o["bin_width"])
            if obs_seen.setdefault(o["name"], (key, ch["name"]))[0] != key:
                c.error(f"channels[{ch['name']}].observable.name", f"observable {o['name']!r} is already used by channel "
                        f"{obs_seen[o['name']][1]!r} with another range or binning: give each such channel its own "
                        "name (e.g. p_sr, p_cr)")
    pnames = {ch["name"]: {p.get("name", p.get("sample")) for p in ch["processes"] if isinstance(p, dict)}
              for ch in channels.values() if isinstance(ch.get("processes"), list)}
    all_procs = set().union(*pnames.values()) if pnames else set()

    def check_selection(v, path, allowed, kind):
        if v == "*" or (isinstance(v, list) and v == ["*"]):
            return
        if not c.strings(v, path):
            return
        for pat in _as_list(v):
            pat = pat[1:] if pat.startswith("!") else pat
            if pat != "*" and not any(fnmatch.fnmatchcase(a, pat) for a in allowed):
                c.error(path, f"{kind} {pat!r} matches nothing (defined: {', '.join(sorted(allowed)) or 'none'})")

    for i, r in enumerate(cfg.get("rate_params", [])):
        path = f"rate_params[{i}]"
        if not c.keys(r, path, required=("name", "processes"), optional=("channels", "init", "range")):
            continue
        c.string(r["name"], f"{path}.name", name=True)
        check_selection(r["processes"], f"{path}.processes", all_procs, "process")
        if "channels" in r:
            check_selection(r["channels"], f"{path}.channels", set(channels), "channel")
        if "init" in r:
            c.number(r["init"], f"{path}.init")
        if "range" in r:
            rr = r["range"]
            if not (isinstance(rr, list) and len(rr) == 2 and all(isinstance(x, (int, float)) for x in rr)
                    and rr[0] < rr[1]):
                c.error(f"{path}.range", "expected [lo, hi] with lo < hi")

    u = cfg.get("uncertainties", {})
    if c.keys(u, "uncertainties", optional=("lnN", "shape_shift", "unconstrained", "mc_stats")):
        names = set()
        for i, x in enumerate(u.get("lnN", [])):
            path = f"uncertainties.lnN[{i}]"
            if not c.keys(x, path, required=("name", "processes"), optional=("kappa", "up", "down", "channels")):
                continue
            c.string(x["name"], f"{path}.name", name=True)
            if x["name"] in names:
                c.error(path, f"duplicate uncertainty name {x['name']!r}")
            names.add(x["name"])
            if "kappa" in x:
                if "up" in x or "down" in x:
                    c.error(path, "give kappa or up+down, not both")
                c.number(x["kappa"], f"{path}.kappa", positive=True)
            elif "up" in x and "down" in x:
                c.number(x["up"], f"{path}.up", positive=True)
                c.number(x["down"], f"{path}.down", positive=True)
            else:
                c.error(path, "give kappa, or up and down")
            check_selection(x["processes"], f"{path}.processes", all_procs, "process")
            if "channels" in x:
                check_selection(x["channels"], f"{path}.channels", set(channels), "channel")
        for i, x in enumerate(u.get("shape_shift", [])):
            path = f"uncertainties.shape_shift[{i}]"
            if not c.keys(x, path, required=("name",), optional=("shift", "stretch", "about", "processes", "channels",
                                                                 "axis")):
                continue
            c.string(x["name"], f"{path}.name", name=True)
            if x["name"] in names:
                c.error(path, f"duplicate uncertainty name {x['name']!r}")
            names.add(x["name"])
            for k in ("shift", "stretch", "about"):
                if k in x:
                    c.number(x[k], f"{path}.{k}")
            if not x.get("shift") and not x.get("stretch"):
                c.error(path, "give a nonzero shift or stretch")
            if "processes" in x:
                check_selection(x["processes"], f"{path}.processes", all_procs, "process")
            if "channels" in x:
                check_selection(x["channels"], f"{path}.channels", set(channels), "channel")
            if "axis" in x:
                c.string(x["axis"], f"{path}.axis")
        if "unconstrained" in u:
            if c.strings(u["unconstrained"], "uncertainties.unconstrained"):
                nuis = names | {v["name"] for ch in channels.values() for p in ch.get("processes", [])
                                if isinstance(p, dict) for v in p.get("variations", []) if isinstance(v, dict)
                                and "name" in v}
                for n in _as_list(u["unconstrained"]):
                    if n not in nuis:
                        c.error("uncertainties.unconstrained", f"unknown nuisance {n!r} (defined: "
                                f"{', '.join(sorted(nuis)) or 'none'})")
        if "mc_stats" in u:
            m = u["mc_stats"]
            if isinstance(m, dict):
                if c.keys(m, "uncertainties.mc_stats", optional=("enabled", "auto", "threshold", "min_rel")):
                    for k in ("enabled", "auto"):
                        if k in m:
                            c.boolean(m[k], f"uncertainties.mc_stats.{k}")
                    for k in ("threshold", "min_rel"):
                        if k in m:
                            c.number(m[k], f"uncertainties.mc_stats.{k}", nonneg=True)
            elif not isinstance(m, bool):
                c.error("uncertainties.mc_stats", "expected true, false or an object")
    # a signal sample should feed at least one channel; an enabled sample feeding none is probably a mistake
    for name, s in samples.items():
        if isinstance(s, dict) and s.get("enabled", True) and not any(name in {p.get("sample") for p in ch["processes"]
                                                                              if isinstance(p, dict)}
                                                                      for ch in channels.values()
                                                                      if isinstance(ch.get("processes"), list)):
            c.error(f"samples[{name}]", "enabled but used by no channel")
    return c.problems


def _boolean(v, key):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"override {key}={v!r}: expected 0/1 or true/false")


def _number(v, key, positive=False, nonneg=False):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ConfigError(f"override {key}={v!r}: expected a number") from None
    if not math.isfinite(x) or (positive and x <= 0) or (nonneg and x < 0):
        raise ConfigError(f"override {key}={v!r}: must be " + ("positive" if positive else "a finite number >= 0"))
    return x


def inputs_param_name(cfg, overrides=None):
    """Name of the builder parameter that carries the step's input files: override `inputs_param`, else the config's
    `inputs_param`, else 'hist_files' (the default of the Mu2eBO kit's `input_param`)."""
    name = (overrides or {}).get("inputs_param") or cfg.get("inputs_param") or DEFAULT_INPUTS_PARAM
    if not isinstance(name, str) or not _NAME.match(name):
        raise ConfigError(f"inputs_param {name!r}: use letters, digits and underscores")
    return name


def split_input_files(value):
    """The input files given as a list or a comma-separated string -> list of local paths / URLs (file:// -> path),
    duplicates dropped, order kept."""
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    out = []
    for x in items:
        x = str(x).strip()
        if x.startswith("file://"):
            x = unquote(urlparse(x).path)
        if x and x not in out:
            out.append(x)
    return out


def _input_matches(pattern, path):
    """True if `path` is selected by a sample's `input` pattern: a pattern with * ? [ is a glob (fnmatch, case sensitive)
    on the file's basename (on the whole path if the pattern contains '/'); a plain string matches as a substring of that."""
    target = path if "/" in pattern else os.path.basename(path)
    if any(ch in pattern for ch in "*?["):
        return fnmatch.fnmatchcase(target, pattern)
    return pattern in target


def resolve_inputs(cfg, inputs, enabled=None, allow_unused=None):
    """Assign the step's input files to the config's input-fed samples (`"input": pattern`): {sample: [file, ...]}.
    The one resolver of the builder and of the kit's `check`. `enabled` maps sample name -> bool (default: the config's
    `enabled`); a disabled sample may match nothing but still claims its files. Raises ConfigError, naming the sample, for
    an enabled sample that matches no input, an input claimed by two samples, a `method: expected` sample that does not get
    exactly one file, inputs given but no sample takes them, and inputs no sample claims (unless `allow_unused`, default
    the config's `allow_unused_inputs`, is true), or input-fed samples without any inputs."""
    inputs = split_input_files(inputs or [])
    allow = cfg.get("allow_unused_inputs", False) if allow_unused is None else allow_unused
    fed = [s for s in cfg["samples"] if "input" in s]
    on = lambda s: (enabled or {}).get(s["name"], s.get("enabled", True))        # noqa: E731
    if not fed:
        if inputs and not allow:
            raise ConfigError(f"{len(inputs)} input file(s) were given but no sample has an 'input' pattern, so nothing uses "
                              f"them: {inputs[:3]}{' ...' if len(inputs) > 3 else ''}; give a sample an 'input', or set "
                              "allow_unused_inputs")
        return {}
    if not inputs:
        names = [s["name"] for s in fed if on(s)]
        if names:
            raise ConfigError(f"sample(s) {', '.join(names)} take their files from the step inputs ('input'), but no input "
                              "files were given (builder parameter hist_files / the kit's input_param)")
        return {s["name"]: [] for s in fed}
    out, claims = {}, {f: [] for f in inputs}
    for s in fed:
        out[s["name"]] = [f for f in inputs if _input_matches(s["input"], f)]
        for f in out[s["name"]]:
            claims[f].append(s["name"])
    for f, owners in claims.items():
        if len(owners) > 1:
            pats = ", ".join(f"{n}: {next(s['input'] for s in fed if s['name'] == n)!r}" for n in owners)
            raise ConfigError(f"input file {f} matches several samples ({pats}); make the 'input' patterns disjoint")
    for s in fed:
        n = s["name"]
        if on(s) and not out[n]:
            raise ConfigError(f"sample '{n}': no input file matches its input pattern {s['input']!r} "
                              f"(inputs: {[os.path.basename(f) for f in inputs[:6]]}{' ...' if len(inputs) > 6 else ''})")
        if on(s) and s["normalization"]["method"] == "expected" and len(out[n]) != 1:
            raise ConfigError(f"sample '{n}': normalization 'expected' needs exactly one input file, "
                              f"pattern {s['input']!r} matched {len(out[n])}")
    unused = [f for f, owners in claims.items() if not owners]
    if unused and not allow:
        raise ConfigError(f"{len(unused)} input file(s) match no sample's 'input' pattern and would be ignored: "
                          f"{unused[:3]}{' ...' if len(unused) > 3 else ''}; fix the patterns or set allow_unused_inputs")
    return out


def check_inputs(config, inputs, overrides=None):
    """Like resolve_inputs for a config (path or dict) and the flat overrides (`enable.<sample>`, `allow_unused_inputs`,
    `inputs_param` are used); never raises: {ok, problems, message, samples: {sample: [files]}}."""
    try:
        cfg = load_config(config)
        ov = parse_overrides(cfg, overrides)
        enabled = {s["name"]: ov["enable"].get(s["name"], s.get("enabled", True)) for s in cfg["samples"]}
        res = resolve_inputs(cfg, inputs, enabled, ov["allow_unused_inputs"])
    except ConfigError as e:
        return dict(ok=False, problems=[str(e)], message=str(e), samples={})
    return dict(ok=True, problems=[], message="", samples=res)


def parse_overrides(cfg, overrides):
    """Check the flat overrides against the config and return them normalized:
    {'scale': {sample: x}, 'exposure': {...}, 'npot': {...}, 'rate': {...}, 'expected': {...}, 'enable': {sample: bool},
     'lnN': {name: kappa}, 'window': {'lo'|'hi'|'bin_width': {None or channel: x}}, 'signal_scale', 'livetime_scale',
     'hist_dir', 'mc_stats', 'plots'}. Unknown keys, samples or names raise ConfigError. `config` is accepted and ignored."""
    samples = {s["name"]: s for s in cfg["samples"]}
    channels = {ch["name"] for ch in cfg["channels"]}
    lnN = {x["name"] for x in cfg.get("uncertainties", {}).get("lnN", [])}
    out = {k: {} for k in SAMPLE_OVERRIDES}
    out.update(lnN={}, window={"lo": {}, "hi": {}, "bin_width": {}}, signal_scale=1., livetime_scale=1.,
               hist_dir=None, mc_stats=None, plots=None, inputs=[], inputs_param=inputs_param_name(cfg, overrides),
               allow_unused_inputs=None)
    for key, value in (overrides or {}).items():
        if value is None or key == "config":
            continue
        if key == out["inputs_param"]:
            out["inputs"] = split_input_files(value)
            continue
        head, _, tail = key.partition(".")
        if head in SAMPLE_OVERRIDES:
            if tail not in samples:
                raise ConfigError(f"override {key}: unknown sample {tail!r} (defined: {', '.join(samples)})")
            norm = samples[tail]["normalization"]["method"]
            if head == "enable":
                out["enable"][tail] = _boolean(value, key)
                continue
            if head == "scale":
                out["scale"][tail] = _number(value, key, nonneg=True)
                continue
            needs = {"exposure": "livetime", "npot": "ngen", "rate": "ngen", "expected": "expected"}[head]
            if norm != needs:
                raise ConfigError(f"override {key}: sample {tail!r} is normalized by '{norm}', "
                                  f"{head} applies to '{needs}' samples")
            out[head][tail] = _number(value, key, positive=True)
        elif head == "lnN":
            if tail not in lnN:
                raise ConfigError(f"override {key}: unknown lnN uncertainty {tail!r} (defined: "
                                  f"{', '.join(sorted(lnN)) or 'none'})")
            out["lnN"][tail] = _number(value, key, positive=True)
        elif head in WINDOW_OVERRIDES:
            if tail and tail not in channels:
                raise ConfigError(f"override {key}: unknown channel {tail!r} (defined: {', '.join(sorted(channels))})")
            what = {"window_lo": "lo", "window_hi": "hi", "bin_width": "bin_width"}[head]
            out["window"][what][tail or None] = _number(value, key, positive=(what == "bin_width"))
        elif not tail and key in ("signal_scale", "livetime_scale"):
            out[key] = _number(value, key, nonneg=True)
        elif not tail and key == "hist_dir":
            out["hist_dir"] = str(value)
        elif not tail and key == "mc_stats":
            out["mc_stats"] = _boolean(value, key)
        elif not tail and key == "plots":
            out["plots"] = _boolean(value, key)
        elif not tail and key == "allow_unused_inputs":
            out["allow_unused_inputs"] = _boolean(value, key)
        elif not tail and key == "inputs_param":
            pass                                              # read by inputs_param_name()
        else:
            known = [f"{p}.<sample>" for p in SAMPLE_OVERRIDES] + ["lnN.<name>"] \
                + [f"{w}[.<channel>]" for w in WINDOW_OVERRIDES] + list(GLOBAL_OVERRIDES) + [out["inputs_param"]]
            raise ConfigError(f"unknown override {key!r}; available: {', '.join(known)}")
    return out


def load_config(config):
    """Read (path or dict) and validate a config; returns the dict. Raises ConfigError listing every problem."""
    if isinstance(config, dict):
        cfg = config
    else:
        if not config:
            raise ConfigError("no config given: pass config=<path to a JSON file>")
        if not os.path.isfile(config):
            raise ConfigError(f"config file {config} does not exist")
        try:
            with open(config) as f:
                cfg = json.load(f)
        except json.JSONDecodeError as e:
            raise ConfigError(f"{config}: not valid JSON: {e}") from None
    problems = validate_config(cfg)
    if problems:
        raise ConfigError(f"invalid config ({len(problems)} problem{'s' * (len(problems) != 1)}):\n  "
                          + "\n  ".join(problems))
    return cfg


def validate(config, overrides=None):
    """Validate a config (path or dict) and the overrides against it without reading any ROOT file. Returns the
    config; raises ConfigError."""
    cfg = load_config(config)
    parse_overrides(cfg, overrides)
    return cfg


#-----------------------------------------------------------------------------------------------------------------------
# Discovery: what can be varied for this config (no ROOT needed)

def _knob(key, kind, value, meaning, touches, **extra):
    return dict(key=key, type=kind, value=value, meaning=meaning, touches=touches, **extra)


def describe_config(config):
    """Describe a config (path or dict) without reading any ROOT file: samples, channels, uncertainties and the `knobs`,
    i.e. every flat override key that is valid for THIS config, with its type, the value the config has now and what it
    touches. Knobs that make no sense here are not listed (`exposure.<s>` only for livetime samples, `npot.<s>`/`rate.<s>`
    only for ngen samples, `expected.<s>` only for expected samples, `signal_scale` only if there is a signal, ...).
    `problems` is the list validate_config() returns; if it is not empty, only `problems` (and `name` if known) is set."""
    if isinstance(config, dict):
        cfg = config
    else:
        try:
            with open(config) as f:
                cfg = json.load(f)
        except (OSError, ValueError) as e:
            return dict(schema=SCHEMA, problems=[f"cannot read config {config}: {e}"], knobs=[])
    problems = validate_config(cfg)
    if problems:
        return dict(schema=SCHEMA, name=cfg.get("name") if isinstance(cfg, dict) else None, problems=problems, knobs=[])

    knobs, samples = [], []
    for s in cfg["samples"]:
        n, norm = s["name"], s["normalization"]
        method = norm["method"]
        enabled = s.get("enabled", True)
        if "input" in s:
            files, n_files, src = None, None, f"from input {s['input']}"
        else:
            files = s["files"] if isinstance(s["files"], list) else [s["files"]]
            n_files, src = len(files), None
        nums = {k: v for k, v in norm.items() if k != "method"}
        samples.append(dict(name=n, signal=bool(s.get("signal", False)), enabled=enabled, normalization=method, numbers=nums,
                            files_mode=s.get("files_mode", "parts" if method == "livetime" else "pooled"),
                            n_files=n_files, scale=s.get("scale", 1.),
                            **(dict(files=src, input=s["input"]) if src else dict(files=files))))
        knobs.append(_knob(f"scale.{n}", "float", s.get("scale", 1.), "multiplies this sample's weight (>= 0)", f"sample {n}"))
        knobs.append(_knob(f"enable.{n}", "bool", enabled, "switch the sample (and its lnN/rate-param entries) on or off",
                           f"sample {n}"))
        if method == "livetime":
            knobs.append(_knob(f"exposure.{n}", "float", norm["exposure"], "exposure in seconds the sample is normalized to (> 0)",
                               f"sample {n}", unit="s"))
        elif method == "ngen":
            knobs.append(_knob(f"npot.{n}", "float", norm["npot"], "protons on target of the normalization (> 0)", f"sample {n}"))
            knobs.append(_knob(f"rate.{n}", "float", norm["rate"], "rate per POT of the normalization (> 0)", f"sample {n}"))
        else:
            knobs.append(_knob(f"expected.{n}", "float", norm["events"], "expected events of the full dataset (> 0)", f"sample {n}"))

    channels = []
    for ch in cfg["channels"]:
        o = ch["observable"]
        channels.append(dict(name=ch["name"], hist=ch["hist"], observable=o["name"], window=[o["lo"], o["hi"]],
                             bin_width=o["bin_width"], fixed_window=bool(ch.get("fixed_window", False)),
                             processes=[p.get("name", p["sample"]) for p in ch["processes"]]))
        for key, val, what in (("window_lo", o["lo"], "lower edge of the observable window"),
                               ("window_hi", o["hi"], "upper edge of the observable window"),
                               ("bin_width", o["bin_width"], "bin width (must divide the window)")):
            knobs.append(_knob(f"{key}.{ch['name']}", "float", val, what, f"channel {ch['name']}"))
    free = [c["name"] for c in channels if not c["fixed_window"]]
    if free:
        for key, what in (("window_lo", "lower window edge"), ("window_hi", "upper window edge"), ("bin_width", "bin width")):
            knobs.append(_knob(key, "float", None, f"{what} of every channel that is not fixed_window (value: per channel)",
                               "channels " + ", ".join(free)))
    sig = [s["name"] for s in samples if s["signal"]]
    live = [s["name"] for s in samples if s["normalization"] == "livetime"]
    if sig:
        knobs.append(_knob("signal_scale", "float", 1., "multiplies every signal sample (>= 0)", "samples " + ", ".join(sig)))
    if live:
        knobs.append(_knob("livetime_scale", "float", 1., "multiplies every livetime-normalized sample (>= 0), e.g. the cosmics",
                           "samples " + ", ".join(live)))

    unc = cfg.get("uncertainties", {})
    lnN = []
    for x in unc.get("lnN", []):
        sym = "kappa" in x
        lnN.append(dict(name=x["name"], kappa=x.get("kappa"), up=x.get("up"), down=x.get("down"), processes=_sel(x["processes"]),
                        channels=_sel(x.get("channels", "*"))))
        knobs.append(_knob(f"lnN.{x['name']}", "float", x["kappa"] if sym else None,
                           "log-normal kappa (> 0); replaces a symmetric kappa or both sides of an asymmetric up/down",
                           f"lnN {x['name']}", **({} if sym else dict(current=dict(up=x["up"], down=x["down"])))))
    mcs = unc.get("mc_stats")
    knobs.append(_knob("mc_stats", "bool", mcs if isinstance(mcs, bool) else (mcs.get("enabled", True) if isinstance(mcs, dict) else None),
                       "MC statistical uncertainty on or off (null: the Model default)", "model"))
    knobs.append(_knob("plots", "bool", True, "write the model figures (<outdir>/figures: the wide-range overview and the pre-fit "
                       "stack of each channel); default on, 0 writes none", "figures"))
    knobs.append(_knob("hist_dir", "str", cfg.get("hist_dir", ""), "directory prepended to relative file names", "all samples"))
    fed = [s["name"] for s in samples if "input" in s]
    inputs = dict(param=inputs_param_name(cfg), samples=fed, allow_unused_inputs=bool(cfg.get("allow_unused_inputs", False)))
    if fed:
        knobs.append(_knob(inputs["param"], "str", None, "the step's input files (comma-separated); required by the build, "
                           "matched to the samples by their 'input' pattern", "samples " + ", ".join(fed)))
        knobs.append(_knob("allow_unused_inputs", "bool", inputs["allow_unused_inputs"],
                           "do not fail when an input file matches no sample", "samples " + ", ".join(fed)))
    uncertainties = dict(lnN=lnN, shape_shift=[dict(name=x["name"], shift=x.get("shift"), processes=_sel(x["processes"]))
                                               for x in unc.get("shape_shift", [])],
                         unconstrained=list(unc.get("unconstrained", [])), mc_stats=mcs,
                         rate_params=[dict(name=x["name"], init=x.get("init"), range=x.get("range")) for x in cfg.get("rate_params", [])])
    return dict(schema=SCHEMA, name=cfg["name"], problems=[], samples=samples, channels=channels, uncertainties=uncertainties,
                inputs=inputs, knobs=knobs)


def validate_report(config, overrides=None):
    """Like validate() but never raises: {ok, problems, message}, one problem per entry (an override problem names its key)."""
    try:
        validate(config, overrides)
    except ConfigError as e:
        msg = str(e)
        problems = [x.strip() for x in msg.split("\n")[1:]] if msg.startswith("invalid config") else [msg]
        return dict(ok=False, problems=problems, message=msg)
    return dict(ok=True, problems=[], message="")


#-----------------------------------------------------------------------------------------------------------------------
# Building

def _resolve(path, hist_dir):
    if os.path.isabs(path) or "://" in path or not hist_dir:
        return path
    return os.path.join(hist_dir, path)


def _norm_weights(mc, name, sample, ov, files):
    """[(Mu2eEvtAnaFile, weight)] for the sample from its normalization (N(gen) / livetime from the Norm trees)."""
    n = sample["normalization"]
    method = n["method"]
    mode = sample.get("files_mode", "parts" if method == "livetime" else "pooled")
    try:
        if method == "expected":
            f = files[0]
            expected = ov["expected"].get(name, n["events"])
            s = mc.Sample(f, expected_events=expected, name=name)
            return [(f, s.weight)]
        if method == "ngen":
            total = ov["npot"].get(name, n["npot"]) * ov["rate"].get(name, n["rate"])
            count = lambda f: f.generated()                       # noqa: E731
        else:
            total = ov["exposure"].get(name, n["exposure"])
            count = lambda f: f.livetime()                        # noqa: E731
        if mode == "pooled":
            denom = sum(count(f) for f in files)
            return [(f, total / denom) for f in files]
        return [(f, total / count(f)) for f in files]
    except mc.InputError as e:
        raise ConfigError(f"sample '{name}' ({method} normalization): {e}. Nothing is estimated in its place; fix the "
                          "input, or state the expected events with normalization method 'expected'") from None


def _window_yield(h, lo, hi):
    eps = 1e-9 * (hi - lo)
    return float(h.Integral(h.FindBin(lo + eps), h.FindBin(hi - eps)))


def make_model(config, **overrides):
    """Build the mu2ecombine Model from a config (path or dict) and flat overrides. Returns (model, info) where info
    holds the expected yields per channel and process in the channel window, the sample weights and the applied
    overrides. Reads the histogram and Norm trees of the files; raises ConfigError for any problem."""
    import mu2ecombine as mc

    cfg = load_config(config)
    ov = parse_overrides(cfg, overrides)
    hist_dir = ov["hist_dir"] if ov["hist_dir"] is not None else cfg.get("hist_dir", "")
    hist_dir = os.path.expandvars(os.path.expanduser(hist_dir)) if hist_dir else ""

    # samples: enabled ones, with their file objects, per-part weights and total scale factor
    enabled, parts = {s["name"]: ov["enable"].get(s["name"], s.get("enabled", True)) for s in cfg["samples"]}, {}
    from_input = resolve_inputs(cfg, ov["inputs"], enabled, ov["allow_unused_inputs"])
    for s in cfg["samples"]:
        name = s["name"]
        if not enabled[name]:
            continue
        if "input" in s:
            paths = from_input[name]
        else:
            paths = [_resolve(os.path.expandvars(p), hist_dir) for p in _as_list(s["files"])]
        files = [mc.Mu2eEvtAnaFile(p) for p in paths]
        weights = _norm_weights(mc, name, s, ov, files)
        factor = ov["scale"].get(name, s.get("scale", 1.))
        if s.get("signal", False):
            factor *= ov["signal_scale"]
        if s["normalization"]["method"] == "livetime":
            factor *= ov["livetime_scale"]
        parts[name] = [(f, w * factor) for f, w in weights]

    def summed(name, getter, label):
        total = None
        for f, w in parts[name]:
            try:
                h = getter(f)
            except mc.InputError as e:
                raise ConfigError(f"sample '{name}' ({label}): {e}") from None
            h.Scale(w)
            if total is None:
                total = h
            else:
                total.Add(h)
        return total

    poi = cfg.get("poi", {})
    model = mc.Model(cfg["name"], poi_range=tuple(poi.get("range", (0., 20.))))
    info = {"name": cfg["name"], "schema": SCHEMA, "channels": {}, "samples": {}, "overrides": _flat(overrides),
            "enabled": enabled}
    if "reference" in poi:
        info["poi_reference"] = poi["reference"]
    for name, plist in parts.items():
        info["samples"][name] = {"weights": [{"file": f.path, "weight": w} for f, w in plist]}

    signals = {s["name"] for s in cfg["samples"] if s.get("signal", False)}
    overview, windows = [], {}
    if not (signals & {n for n, e in enabled.items() if e}):
        raise ConfigError("no enabled signal sample: mark at least one enabled sample with \"signal\": true")
    for chc in cfg["channels"]:
        o = chc["observable"]
        win = {}
        for what in ("lo", "hi", "bin_width"):
            d = ov["window"][what]
            # an override without a channel suffix skips the channels marked "fixed_window" (e.g. control regions)
            general = o[what] if chc.get("fixed_window", False) else d.get(None, o[what])
            win[what] = d.get(chc["name"], general)
        if win["hi"] <= win["lo"]:
            raise ConfigError(f"channel '{chc['name']}': window [{win['lo']}, {win['hi']}] is empty")
        try:
            obs = mc.observable(o["name"], win["lo"], win["hi"], bin_width=win["bin_width"], title=o.get("title"))
        except mc.ModelError as e:
            raise ConfigError(f"channel '{chc['name']}': {e}") from None
        ch = model.channel(chc["name"], obs, title=chc.get("title"))
        windows[chc["name"]] = (win["lo"], win["hi"], o.get("title") or o["name"])
        yields = info["channels"][chc["name"]] = {"window": [win["lo"], win["hi"]], "bin_width": win["bin_width"],
                                                  "yields": {}}
        for p in chc["processes"]:
            sname = p["sample"]
            if not enabled[sname]:
                continue
            pname = p.get("name", sname)
            hpath = p.get("hist", chc["hist"])
            nominal = summed(sname, lambda f: f.hist(hpath), hpath)
            variations = {}
            for v in p.get("variations", []):
                if "systematic" in v:
                    sysname, sset, vh = v["systematic"], v["set"], v.get("hist", "obs")
                    try:
                        up = summed(sname, lambda f: f.variation(sysname, sset, vh)[0], f"{sysname} up")
                        down = summed(sname, lambda f: f.variation(sysname, sset, vh)[1], f"{sysname} down")
                    except mc.InputError as e:
                        raise ConfigError(f"sample '{sname}' variation '{v['name']}': {e}") from None
                else:
                    up = summed(sname, lambda f: f.hist(v["up"]), v["up"])
                    down = summed(sname, lambda f: f.hist(v["down"]), v["down"])
                variations[v["name"]] = (up, down, v.get("mode", "shape"))
            shape = mc.Template(nominal, variations=variations) if variations else nominal
            try:
                ch.add(pname, shape, signal=sname in signals, title=_title(cfg, sname))
            except (mc.ModelError, ValueError) as e:
                raise ConfigError(f"channel '{chc['name']}' process '{pname}': {e}") from None
            overview.append(dict(channel=chc["name"], process=pname, signal=sname in signals, title=_title(cfg, sname) or pname,
                                 hist=nominal.Clone(f"_ov_{chc['name']}_{pname}"), color=ch.processes[pname].color))
            yields["yields"][pname] = _window_yield(nominal, win["lo"], win["hi"])

    present = {pname for ch in info["channels"].values() for pname in ch["yields"]}
    for r in cfg.get("rate_params", []):
        if not any(_matches(pn, r["processes"]) for pn in present):
            continue            # every process it names is disabled
        model.rate_param(r["name"], _sel(r["processes"]), channels=_sel(r.get("channels", "*")),
                         init=r.get("init", 1.), range=tuple(r.get("range", (0., 10.))))
    if SCALE_PARAMETER not in {r["name"] for r in cfg.get("rate_params", [])}:
        # the exposure scale of the livetime_scan task: every process, frozen at 1 by every task (a declared rate_param of
        # that name replaces it)
        model.rate_param(SCALE_PARAMETER, "*", init=1., range=(0., 100.))
        info["auto_rate_params"] = [SCALE_PARAMETER]
    u = cfg.get("uncertainties", {})
    for x in u.get("lnN", []):
        if not any(_matches(pn, x["processes"]) for pn in present):
            continue
        value = ov["lnN"][x["name"]] if x["name"] in ov["lnN"] else x.get("kappa", (x.get("up"), x.get("down")))
        model.lnN(x["name"], value, processes=_sel(x["processes"]), channels=_sel(x.get("channels", "*")))
    for x in u.get("shape_shift", []):
        model.shape_shift(x["name"], shift=x.get("shift", 0.), stretch=x.get("stretch", 0.), about=x.get("about"),
                          processes=_sel(x.get("processes", "*")), channels=_sel(x.get("channels", "*")),
                          axis=x.get("axis"))
    if "unconstrained" in u:
        model.unconstrained(*_as_list(u["unconstrained"]))
    ms = ov["mc_stats"] if ov["mc_stats"] is not None else u.get("mc_stats")
    if isinstance(ms, bool):
        model.mc_stats(enabled=ms, auto=False)
    elif isinstance(ms, dict):
        model.mc_stats(**{"enabled": True, "auto": False, **ms})
    model.overview = dict(entries=overview, windows=windows)      # read by write_overview()
    model.figure_label = (cfg["name"], poi.get("reference", {}).get("label"))
    return model, info


def _sel(v):
    return v if isinstance(v, str) else list(v)


def _matches(name, patterns):
    from mu2ecombine.model import matches
    return matches(name, patterns)


def _title(cfg, sample):
    for s in cfg["samples"]:
        if s["name"] == sample:
            return s.get("title")


def _flat(overrides):
    return {k: v for k, v in (overrides or {}).items() if v is not None and k != "config"}


MAX_OVERVIEW_BINS = 200      # a finer source histogram is merged for display ...
TARGET_OVERVIEW_BINS = 100   # ... to at most this many bins


def _merge_factor(nbins):
    """Number of source bins merged per display bin: 1 up to MAX_OVERVIEW_BINS bins, else the smallest divisor of nbins
    that gives at most TARGET_OVERVIEW_BINS bins (the plain ceiling if no divisor is within a factor 2 of it)."""
    if nbins <= MAX_OVERVIEW_BINS:
        return 1
    least = -(-nbins // TARGET_OVERVIEW_BINS)
    for f in range(least, 2 * least + 1):
        if nbins % f == 0:
            return f
    return least


def _display(h):
    """(edges, values, errors, merge factor) of a source histogram, merged for display if it is very fine."""
    import numpy as np
    n = h.GetNbinsX()
    edges = np.array([h.GetXaxis().GetBinLowEdge(i) for i in range(1, n + 2)])
    vals = np.array([h.GetBinContent(i) for i in range(1, n + 1)])
    var = np.array([h.GetBinError(i) ** 2 for i in range(1, n + 1)])
    f = _merge_factor(n)
    if f > 1:
        starts = np.arange(0, n, f)
        vals, var = np.add.reduceat(vals, starts), np.add.reduceat(var, starts)
        edges = np.append(edges[starts], edges[-1])
    return edges, vals, var, f


def _overview_channel(entries, window, obs_title, path, logy, label):
    """One wide-range figure: the backgrounds stacked (smallest at the bottom), the signals as lines, MC statistical
    error bars on the stacked total and the fit window marked."""
    import numpy as np
    import ROOT
    from mu2ecombine import plots
    plots._style()
    shown = [(e,) + _display(e["hist"]) for e in entries]
    edges = shown[0][1]
    bkg = sorted([x for x in shown if not x[0]["signal"]], key=lambda x: x[2].sum())
    sig = [x for x in shown if x[0]["signal"]]
    merged = shown[0][4]
    c = plots._single_canvas()
    keep = []
    cumulative, var, stack = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1), []
    for i, (e, _, v, w, _) in enumerate(bkg):
        cumulative, var = cumulative + v, var + w
        h = plots._hist(f"_ov_stack_{i}", edges, cumulative)
        color = e["color"]
        h.SetFillColor((ROOT.TColor.GetColor(color) if isinstance(color, str) else int(color)) if color is not None
                       else ROOT.TColor.GetColor(plots.COLORS[i % len(plots.COLORS)]))
        h.SetLineColor(ROOT.kBlack)
        h.SetLineWidth(1)
        stack.append((e, h))
    total = plots._hist("_ov_total", edges, cumulative, np.sqrt(var))
    total.SetMarkerStyle(1)
    total.SetMarkerSize(0)
    total.SetLineColor(ROOT.kBlack)
    total.SetLineWidth(2)
    sig_hists = []
    for i, (e, _, v, _, _) in enumerate(sig):
        h = plots._hist(f"_ov_sig_{i}", edges, v)
        h.SetLineColor(ROOT.TColor.GetColor(e["color"]) if isinstance(e["color"], str) else
                       (int(e["color"]) if e["color"] is not None else [ROOT.kRed, ROOT.kMagenta + 1, ROOT.kGreen + 2][i % 3]))
        h.SetLineWidth(2)
        sig_hists.append((e, h))
    top = max([(cumulative + np.sqrt(var)).max()] + [h.GetMaximum() for _, h in sig_hists] + [1e-9])
    allv = np.concatenate([cumulative] + [h_v for _, _, h_v, _, _ in sig] + [cumulative])
    frame = plots._hist("_ov_frame", edges, np.zeros(len(edges) - 1))
    unit_title = plots._bin_width_title(obs_title, edges)
    frame.SetTitle(f";{obs_title};{unit_title}")
    plots._axes(frame, 0.05, 0.05, 1.2 if not logy else 1.2)
    if logy:
        lo, hi = plots._log_range(allv, top)
        frame.SetMinimum(lo)
        frame.SetMaximum(lo * (top / lo) ** (1. / 0.73) if top > lo else 10 * lo)
    else:
        frame.SetMinimum(0.)
        frame.SetMaximum(1.4 * top)
    frame.Draw("axis")
    ymin, ymax = frame.GetMinimum(), frame.GetMaximum()
    lo_w, hi_w = max(window[0], edges[0]), min(window[1], edges[-1])
    box = ROOT.TBox(lo_w, ymin, hi_w, ymax)
    box.SetFillColorAlpha(ROOT.kAzure - 9, 0.25)
    box.SetLineWidth(0)
    box.Draw()
    lines = []
    for x in (lo_w, hi_w):
        ln = ROOT.TLine(x, ymin, x, ymax)
        ln.SetLineStyle(2)
        ln.SetLineColor(ROOT.kAzure + 2)
        ln.Draw()
        lines.append(ln)
    for _, h in reversed(stack):
        h.Draw("hist same")
    for _, h in sig_hists:
        h.Draw("hist same")
    if stack:
        total.Draw("E same")
    leg = ROOT.TLegend(0.03 + c.GetLeftMargin(), 0.72, 0.98 - c.GetRightMargin(), 0.97 - c.GetTopMargin())
    leg.SetNColumns(3)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextFont(plots.FONT)
    leg.SetTextSize(0.04)
    for e, h in sig_hists:
        leg.AddEntry(h, e["title"], "L")
    for e, h in reversed(stack):
        leg.AddEntry(h, e["title"], "F")
    if stack:
        leg.AddEntry(total, "MC stat. unc.", "LE")
    leg.AddEntry(box, "Fit window", "F")
    leg.Draw()
    plots._header(c, label, keep)
    c.SetLogy(logy)
    c.RedrawAxis()
    c.SaveAs(path)
    c.Close()
    return merged


def write_overview(model, figdir):
    """<figdir>/<channel>_overview.png and _overview_log.png for each channel: every enabled sample's normalized source
    histogram over its full range (same histogram, weights and scales as the model), the backgrounds stacked, the signals as
    lines, the fit window marked and MC statistical error bars on the total. A source histogram of more than
    MAX_OVERVIEW_BINS bins is merged for display (the bin width is in the y axis title). Returns the file paths."""
    data = getattr(model, "overview", None)
    if not data:
        return []
    os.makedirs(figdir, exist_ok=True)
    paths = []
    for name, (lo, hi, obs_title) in data["windows"].items():
        entries = [e for e in data["entries"] if e["channel"] == name]
        if not entries:
            continue
        for suffix, logy in (("", False), ("_log", True)):
            path = os.path.join(figdir, f"{name}_overview{suffix}.png")
            _overview_channel(entries, (lo, hi), obs_title, path, logy, model.figure_label)
            paths.append(path)
    return paths


def _dropped_processes(outdir, info):
    """[{channel, process, yield}] of the enabled processes that are not in the written card (no expected events in the
    channel window; mu2ecombine drops them)."""
    try:
        with open(os.path.join(outdir, "model.json")) as f:
            written = json.load(f)["channels"]
    except (OSError, ValueError, KeyError):
        return []
    out = []
    for ch, d in info["channels"].items():
        kept = set(written.get(ch, {}).get("processes", {}))
        out += [dict(channel=ch, process=p, window_yield=y, reason="no expected events in the channel window")
                for p, y in d["yields"].items() if p not in kept]
    return out


def build(outdir, config="", **overrides):
    """Builder entry point (Mu2eStat contract): build the model of the JSON `config` with the flat overrides (see the
    module docstring and docs/config_builder.md) into `outdir`; returns outdir. Also writes config_builder.json there
    (the expected yields and sample weights, for inspection) and, unless `plots=0`, the figures in <outdir>/figures
    (the per-channel pre-fit stacks of mu2ecombine and the wide-range overviews). A figure failure does not fail the
    build: it is recorded in config_builder.json under `figure_warnings`."""
    model, info = make_model(config, **overrides)
    plots = overrides.get("plots")
    plots = True if plots is None else _boolean(plots, "plots")
    os.makedirs(outdir, exist_ok=True)
    warnings = []
    try:
        model.write(outdir, plots=plots)
    except Exception as e:                       # the model files are written before the figures
        if not os.path.isfile(os.path.join(outdir, "combined.txt")):
            raise
        warnings.append(f"pre-fit figures: {type(e).__name__}: {e}")
    figures = []
    if plots:
        try:
            write_overview(model, os.path.join(outdir, "figures"))
        except Exception as e:
            warnings.append(f"overview figures: {type(e).__name__}: {e}")
        figdir = os.path.join(outdir, "figures")
        figures = sorted(os.path.join(figdir, f) for f in os.listdir(figdir) if f.endswith(".png")) if os.path.isdir(figdir) else []
    info["plots"] = plots
    dropped = _dropped_processes(outdir, info)
    if dropped:
        info["dropped_processes"] = dropped
        for d in dropped:
            print(f"WARNING: channel {d['channel']}: process {d['process']} has no expected events in the window; "
                  "dropped from the card", file=sys.stderr)
    info["figures"] = figures
    if warnings:
        info["figure_warnings"] = warnings
        for w in warnings:
            print(f"WARNING: {w}", file=sys.stderr)
    with open(os.path.join(outdir, "config_builder.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    return outdir


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m mu2estat.config_builder",
                                description="Validate a config-builder JSON file and its overrides without ROOT files.")
    p.add_argument("--validate", metavar="CONFIG", required=True)
    p.add_argument("overrides", nargs="*", help="key=value overrides to check, e.g. scale.cosmics=1.2")
    args = p.parse_args(argv)
    ov = {}
    for item in args.overrides:
        if "=" not in item:
            print(f"override {item!r} is not of the form key=value", file=sys.stderr)
            return 2
        k, v = item.split("=", 1)
        ov[k] = v
    try:
        cfg = validate(args.validate, ov)
    except ConfigError as e:
        print(f"INVALID: {e}", file=sys.stderr)
        return 1
    n_on = sum(1 for s in cfg["samples"] if ov.get(f"enable.{s['name']}", s.get("enabled", True)) not in (False, "0", 0))
    print(f"OK: {cfg['name']}: {len(cfg['channels'])} channels, {len(cfg['samples'])} samples ({n_on} enabled), "
          f"{len(ov)} overrides")
    return 0


if __name__ == "__main__":
    sys.exit(main())
