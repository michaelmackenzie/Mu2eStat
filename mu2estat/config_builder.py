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

SCHEMA = "mu2estat.config_builder/2"
SCHEMA_V1 = "mu2estat.config_builder/1"      # still accepted, without the /2 keys (they say "requires schema /2")
SCHEMAS = (SCHEMA_V1, SCHEMA)
SCALE_PARAMETER = "yieldScale"      # the rate parameter the livetime_scan task scans (same as studies._common.SCALE_PARAMETER)

# flat override families: prefix -> what the suffix names
SAMPLE_OVERRIDES = ("scale", "exposure", "npot", "rate", "expected", "enable", "ngen", "generated_livetime", "events", "weight",
                    "spectrum_width")
# sample override -> (normalization methods it applies to, key of the normalization block); `scale` and `enable` apply to all
V2_SAMPLE_OVERRIDES = ("ngen", "generated_livetime", "events", "weight", "spectrum_width")
NORM_KEYS = {"exposure": (("livetime",), "exposure"), "npot": (("ngen",), "npot"), "rate": (("ngen",), "rate"),
             "expected": (("expected",), "events"), "ngen": (("ngen",), "ngen"),
             "generated_livetime": (("livetime",), "generated_livetime"), "events": (("ngen", "livetime", "weight"), "events"),
             "weight": (("weight",), "weight"), "spectrum_width": (("ngen",), "spectrum_width")}
GLOBAL_OVERRIDES = ("config", "hist_dir", "signal_scale", "livetime_scale", "mc_stats", "plots", "inputs_param", "allow_unused_inputs",
                    "npot_scale", "poi_lo", "poi_hi", "workspace", "binned", "counting", "empty_process")
# per-process shape overrides: <head>.<channel>.<process> or <head>.<process> (every channel with that process); `binned` and
# prior.<nuisance> are described in parse_overrides
SHAPE_OVERRIDES = ("shape", "function", "order", "fit_range_lo", "fit_range_hi", "fit_range", "shape_hists", "shape_combine",
                   "params", "binned", "rate_from", "rate_scale", "tail")
COMBINES = ("sum", "unit", "weights")
DATA_SOURCES = ("asimov", "sample", "file", "model", "toy")
# function families of mu2ecombine.Envelope (mu2ecombine.ALL_FAMILIES; a test keeps the two in step: no ROOT import here)
ENVELOPE_FAMILIES = ("chebychev", "bernstein", "exponential", "power", "laurent", "inv_poly", "exp_poly", "endpoint",
                     "gaussian", "gauss_poly", "gauss_expo", "gauss_power")
DEFAULT_TOY_SEED = 123456
ENVELOPE_NAME = "env"
PRIORS = ("off", "constrained", "free")
V2_TOP_KEYS = ("empty_process", "workspace", "groups", "card_comments", "figure_label", "scale_params", "counting")
COUNTING_WINDOWS = ("optimize", "full")
COUNTING_DIR = "cc"
MODES = ("shape", "shape_only", "rate")      # variation modes of mu2ecombine.shapes.MODES (repeated: no ROOT import here)
DEFAULT_INPUTS_PARAM = "hist_files"
WINDOW_OVERRIDES = ("window_lo", "window_hi", "bin_width")      # optionally with a channel suffix: window_lo.sr

# DEFAULTS tell the Mu2eStat CLI how to coerce the string parameters of the fixed names; the dotted overrides
# (scale.<sample>, ...) are coerced here.
DEFAULTS = dict(config="", hist_dir="", signal_scale=1., livetime_scale=1., window_lo=None, window_hi=None,
                bin_width=None, mc_stats=None, plots=None, inputs_param="", allow_unused_inputs=None, npot_scale=1.,
                poi_lo=None, poi_hi=None, workspace=None, binned=None, counting=None, empty_process=None)

EMPTY_PROCESS_MODES = ("drop", "error")      # what to do with a background that is empty after cuts (default "drop")

_NAME = re.compile(r"^[A-Za-z0-9_]+$")


class ConfigError(ValueError):
    """The config or an override is invalid; the message names the key path."""


#-----------------------------------------------------------------------------------------------------------------------
# Schema checking (no ROOT needed)

class _Checker:
    def __init__(self, v2=True):
        self.problems = []
        self.v2 = v2             # the config's schema is /2: the keys listed as `v2` in keys() are allowed

    def error(self, path, msg):
        self.problems.append(f"{path}: {msg}" if path else msg)

    def keys(self, obj, path, required=(), optional=(), v2=()):
        """Check the keys of an object; `v2` keys are accepted only if the config's schema is /2."""
        if not isinstance(obj, dict):
            self.error(path, f"expected an object, got {type(obj).__name__}")
            return False
        for k in obj:
            if k in v2 and not self.v2:
                self.error(f"{path}.{k}" if path else k, f"requires schema {SCHEMA!r}")
            elif k not in required and k not in optional and k not in v2:
                self.error(f"{path}.{k}" if path else k, "unknown key (allowed: "
                           f"{', '.join(sorted(set(required) | set(optional) | set(v2)))})")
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
    c = _Checker(isinstance(cfg, dict) and cfg.get("schema") == SCHEMA)
    if not c.keys(cfg, "", required=("schema", "name", "channels", "samples"),
                  optional=("hist_dir", "poi", "uncertainties", "rate_params", "description", "inputs_param",
                            "allow_unused_inputs"), v2=V2_TOP_KEYS):
        return c.problems
    if cfg["schema"] not in SCHEMAS:
        c.error("schema", f"unsupported schema {cfg['schema']!r}, expected {SCHEMA!r} (or the older {SCHEMA_V1!r})")
    c.string(cfg["name"], "name", name=True)
    if "workspace" in cfg:
        c.boolean(cfg["workspace"], "workspace")
    if "empty_process" in cfg and cfg["empty_process"] not in EMPTY_PROCESS_MODES:
        c.error("empty_process", f"expected one of {', '.join(EMPTY_PROCESS_MODES)}, got {cfg['empty_process']!r}")
    if "figure_label" in cfg:
        fl = cfg["figure_label"]
        if not (isinstance(fl, list) and 1 <= len(fl) <= 2 and all(x is None or (isinstance(x, str) and x) for x in fl)):
            c.error("figure_label", "expected [left, right] (one or two strings or nulls)")
    if "card_comments" in cfg:
        cc = cfg["card_comments"]
        if not (isinstance(cc, list) and all(isinstance(x, str) and x and "\n" not in x for x in cc)):
            c.error("card_comments", "expected a list of one-line strings (written as '# ...' lines at the top of every card)")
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
                          optional=("files", "input", "signal", "enabled", "scale", "title", "files_mode"), v2=("color", "data")):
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
            for k in ("signal", "enabled", "data"):
                if k in s:
                    c.boolean(s[k], f"{path}.{k}")
            if s.get("data") and s.get("signal"):
                c.error(path, "a data sample ('data': true) cannot be a signal")
            if "scale" in s:
                c.number(s["scale"], f"{path}.scale", nonneg=True)
            if "title" in s:
                c.string(s["title"], f"{path}.title")
            if "color" in s and not (isinstance(s["color"], int) and not isinstance(s["color"], bool)
                                     or (isinstance(s["color"], str) and re.match(r"^#[0-9A-Fa-f]{6}$", s["color"]))):
                c.error(f"{path}.color", "expected a ROOT color index or a string '#rrggbb'")
            if "files_mode" in s and s["files_mode"] not in ("pooled", "parts"):
                c.error(f"{path}.files_mode", "use 'pooled' or 'parts'")
            n = s["normalization"]
            npath = f"{path}.normalization"
            if not c.keys(n, npath, required=("method",),
                          optional=("npot", "rate", "exposure", "events", "ngen", "generated_livetime", "weight",
                                    "spectrum_width")):
                continue
            # method -> (required keys, optional keys); the optional ones and the 'weight' method are schema /2
            need = {"ngen": (("npot", "rate"), ("ngen", "events", "spectrum_width")),
                    "livetime": (("exposure",), ("generated_livetime", "events")),
                    "expected": (("events",), ()), "weight": (("weight",), ("events",))}
            m = n["method"]
            if m not in need:
                c.error(f"{npath}.method", f"unknown method {m!r}, use ngen, livetime, expected or weight")
                continue
            req, opt = need[m]
            if m == "weight" and not c.v2:
                c.error(f"{npath}.method", f"'weight' requires schema {SCHEMA!r}")
            for k in n:
                if k == "method":
                    continue
                if k not in req + opt:
                    c.error(f"{npath}.{k}", f"not used by method '{m}' (it takes {', '.join(req + opt)})")
                elif k in opt and not c.v2:
                    c.error(f"{npath}.{k}", f"requires schema {SCHEMA!r}")
            for k in req:
                if k not in n:
                    c.error(f"{npath}.{k}", f"required by method '{m}'")
            for k in req + opt:
                if k in n:
                    c.number(n[k], f"{npath}.{k}", positive=True)
            count = {"ngen": "ngen", "livetime": "generated_livetime"}.get(m)
            if count and "events" in n and count not in n:
                c.error(f"{npath}.events", f"the completeness 'events' needs the explicit '{count}' (with the Norm tree's "
                        "count the builder already corrects for events not processed); the override "
                        f"{count}.{s.get('name')} can supply it")
            nfiles = len(_as_list(s["files"])) if "files" in s and isinstance(_as_list(s["files"]), list) else 1
            if count and count in n and nfiles > 1 and s.get("files_mode", "parts" if m == "livetime" else "pooled") == "parts":
                c.error(f"{path}.files_mode", f"an explicit '{count}' is the total of all the files: use 'pooled' (or one file)")
            if m == "expected" and "files" in s and isinstance(_as_list(s["files"]), list) and len(_as_list(s["files"])) != 1:
                c.error(f"{path}.files", "method 'expected' needs exactly one file")

    channels = {}
    if not isinstance(cfg["channels"], list) or not cfg["channels"]:
        c.error("channels", "expected a non-empty list")
    else:
        for i, ch in enumerate(cfg["channels"]):
            path = f"channels[{ch['name'] if isinstance(ch, dict) and isinstance(ch.get('name'), str) else i}]"
            if not c.keys(ch, path, required=("name", "observable", "hist", "processes"),
                          optional=("title", "fixed_window"), v2=("blind", "data", "envelope")):
                continue
            if not c.string(ch["name"], f"{path}.name", name=True):
                continue
            if ch["name"] in channels:
                c.error(path, "duplicate channel name")
            channels[ch["name"]] = ch
            c.string(ch["hist"], f"{path}.hist")
            if "fixed_window" in ch:
                c.boolean(ch["fixed_window"], f"{path}.fixed_window")
            if "blind" in ch:
                b = ch["blind"]
                if not (isinstance(b, list) and len(b) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                                    for x in b) and b[0] < b[1]):
                    c.error(f"{path}.blind", "expected [lo, hi] with lo < hi (the window excluded from envelope fits "
                            "and marked on figures)")
            if "data" in ch:
                _check_data(c, ch["data"], f"{path}.data", samples)
            if "envelope" in ch:
                _check_envelope(c, ch["envelope"], f"{path}.envelope")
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
            if isinstance(ch.get("envelope"), dict) and ch["envelope"].get("name", ENVELOPE_NAME) in {
                    p.get("name", p.get("sample")) for p in procs if isinstance(p, dict)}:
                c.error(f"{path}.envelope", f"the envelope process name {ch['envelope'].get('name', ENVELOPE_NAME)!r} is also a "
                        "process of the channel (set envelope.name)")
            for j, p in enumerate(procs):
                pp = f"{path}.processes[{j}]"
                if not c.keys(p, pp, required=("sample",), optional=("name", "hist", "variations"), v2=("shape", "rate", "rate_fallback", "tail")):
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
                if "shape" in p:
                    _check_shape(c, p["shape"], f"{pp}.shape")
                if "rate" in p:
                    _check_rate(c, p["rate"], f"{pp}.rate")
                if "rate_fallback" in p:
                    _check_rate_fallback(c, p["rate_fallback"], f"{pp}.rate_fallback")
                if "tail" in p:
                    _check_tail(c, p["tail"], f"{pp}.tail")
                    if "rate" in p:
                        c.error(pp, "'tail' replaces bins of the process histogram; it cannot be combined with 'rate' (the "
                                "rate histogram is the control region's)")
                if "rate" in p and "rate_fallback" in p:
                    c.error(pp, "give either 'rate' (always take the rate from other histograms) or 'rate_fallback' (only "
                            "if the process histogram has no events)")
                vnames = set()
                for k, v in enumerate(p.get("variations", [])):
                    vp = f"{pp}.variations[{k}]"
                    if not c.keys(v, vp, required=("name",), optional=("systematic", "set", "hist", "up", "down",
                                                                         "mode"), v2=("sets",)):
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
                        if ("set" in v) == ("sets" in v):
                            c.error(vp, "give exactly one of 'set' (the selection set number) and 'sets' (a list: the "
                                    "histograms of the sets are summed)")
                        elif "set" in v and (isinstance(v["set"], bool) or not isinstance(v["set"], (int, str))):
                            c.error(f"{vp}.set", "expected the selection set number")
                        elif "sets" in v and not (isinstance(v["sets"], list) and v["sets"] and all(
                                isinstance(x, (int, str)) and not isinstance(x, bool) for x in v["sets"])):
                            c.error(f"{vp}.sets", "expected a non-empty list of selection set numbers")
                    else:
                        if "up" not in v or "down" not in v:
                            c.error(vp, "give both up and down")
                        for k2 in ("up", "down"):
                            if k2 in v:
                                c.string(v[k2], f"{vp}.{k2}")
                        for k2 in ("set", "sets", "hist"):
                            if k2 in v:
                                c.error(f"{vp}.{k2}", "only used with 'systematic'")
                    if "mode" in v and v["mode"] not in MODES:
                        c.error(f"{vp}.mode", f"unknown mode {v['mode']!r}, use one of {', '.join(MODES)}")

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
    all_procs |= {ch["envelope"].get("name", ENVELOPE_NAME) for ch in channels.values()
                  if isinstance(ch.get("envelope"), dict) and isinstance(ch["envelope"].get("name", ENVELOPE_NAME), str)}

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
        if not c.keys(r, path, required=("name", "processes"), optional=("channels", "init", "range"), v2=("frozen",)):
            continue
        c.string(r["name"], f"{path}.name", name=True)
        if "frozen" in r:
            c.boolean(r["frozen"], f"{path}.frozen")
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
    if c.keys(u, "uncertainties", optional=("lnN", "shape_shift", "unconstrained", "mc_stats"), v2=("params",)):
        names = set()
        for i, x in enumerate(u.get("lnN", [])):
            path = f"uncertainties.lnN[{i}]"
            if not _check_lnN(c, x, path, check_selection, all_procs, channels):
                continue
            if x["name"] in names:
                c.error(path, f"duplicate uncertainty name {x['name']!r}")
            names.add(x["name"])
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
        if "params" in u:
            if not isinstance(u["params"], list) or not u["params"]:
                c.error("uncertainties.params", "expected a non-empty list")
            else:
                seen_params = set()
                for i, x in enumerate(u["params"]):
                    path = f"uncertainties.params[{i}]"
                    if not c.keys(x, path, required=("name", "sigma"), optional=("mean",)):
                        continue
                    c.string(x["name"], f"{path}.name", name=True)
                    if x["name"] in names or x["name"] in seen_params:
                        c.error(path, f"duplicate uncertainty name {x['name']!r}")
                    seen_params.add(x["name"])
                    c.number(x["sigma"], f"{path}.sigma", positive=True)
                    if "mean" in x:
                        c.number(x["mean"], f"{path}.mean")
    sp = cfg.get("scale_params")
    if sp is not None and c.keys(sp, "scale_params", optional=("processes", "init", "range", "frozen")):
        if "processes" in sp:
            check_selection(sp["processes"], "scale_params.processes", all_procs, "process")
        if "init" in sp:
            c.number(sp["init"], "scale_params.init")
        if "frozen" in sp:
            c.boolean(sp["frozen"], "scale_params.frozen")
        if "range" in sp:
            rr = sp["range"]
            if not (isinstance(rr, list) and len(rr) == 2 and all(isinstance(x, (int, float)) for x in rr) and rr[0] < rr[1]):
                c.error("scale_params.range", "expected [lo, hi] with lo < hi")
        clash = sorted({f"scale_{p}" for p in all_procs} & {r.get("name") for r in cfg.get("rate_params", [])
                                                           if isinstance(r, dict)})
        for n_ in clash:
            c.error("scale_params", f"the rate parameter {n_!r} is also declared in rate_params")
    if "counting" in cfg:
        rate_names = {r.get("name") for r in cfg.get("rate_params", []) if isinstance(r, dict)} | {SCALE_PARAMETER} | {
            f"scale_{p}" for p in all_procs}
        _check_counting(c, cfg["counting"], "counting", channels, check_selection, all_procs, rate_names)
    if "groups" in cfg:
        g = cfg["groups"]
        if isinstance(g, dict) and g:
            known = _nuisance_names(cfg, channels)
            for gname, pats in g.items():
                gp = f"groups.{gname}"
                if not _NAME.match(str(gname)):
                    c.error(gp, f"group name {gname!r}: use letters, digits and underscores")
                    continue
                if not c.strings(pats, gp):
                    continue
                for pat in _as_list(pats):
                    if not any(fnmatch.fnmatchcase(k, pat) for k in known):
                        c.error(gp, f"pattern {pat!r} matches no nuisance (defined: {', '.join(sorted(known)) or 'none'})")
        else:
            c.error("groups", "expected an object {group name: nuisance name or pattern (or a list of them)}")
    # a signal sample should feed at least one channel; an enabled sample feeding none is probably a mistake
    for name, s in samples.items():
        if isinstance(s, dict) and s.get("enabled", True) and not s.get("data", False) and not any(name in {p.get("sample") for p in ch["processes"]
                                                                              if isinstance(p, dict)}
                                                                      for ch in channels.values()
                                                                      if isinstance(ch.get("processes"), list)):
            c.error(f"samples[{name}]", "enabled but used by no channel")
    return c.problems


# parameters of the predefined functions of mu2ecombine.pdfs (default_params), to validate `params` without importing ROOT
FIT_FUNCTIONS = ("gauss", "cb", "dscb", "landau_cb", "exponential", "power", "chebychev", "bernstein", "exp_poly", "endpoint")
ORDER_FUNCTIONS = ("chebychev", "bernstein", "exp_poly", "endpoint")
_FIXED_PARAMS = {"gauss": ("mean", "sigma"), "cb": ("mean", "sigma", "alpha", "n"),
                 "dscb": ("mean", "sigma", "sigmaR", "alphaL", "nL", "alphaR", "nR"),
                 "landau_cb": ("mean", "a", "b", "alpha1", "n1", "alpha2", "n2"), "exponential": ("slope",),
                 "power": ("index",)}
SHAPE_MODELS = ("template", "fit", "uniform")


def function_params(function, order=None):
    """Names of the parameters of a predefined function (mu2ecombine.pdfs.make_pdf), for the given order (default as there:
    0 for endpoint, else 2)."""
    n = (0 if function == "endpoint" else 2) if order is None else int(order)
    if function in _FIXED_PARAMS:
        return list(_FIXED_PARAMS[function])
    if function in ("chebychev", "exp_poly"):
        return [f"c{i}" for i in range(1, n + 1)]
    if function == "bernstein":
        return [f"c{i}" for i in range(0, n + 1)]
    if function == "endpoint":
        return ["e0", "a"] + [f"c{i}" for i in range(1, n + 1)]
    return []


def shape_problems(shape):
    """[(subpath, message)] problems of a resolved shape dict (also used for the shape after overrides)."""
    out = []
    model = shape.get("model", "template")
    if model not in SHAPE_MODELS:
        return [("model", f"unknown model {model!r}, use {', '.join(SHAPE_MODELS)}")]
    fitted = model in ("fit", "uniform")
    for k in ("function", "order", "params", "binned", "fit_range", "fit_range_note"):
        if k in shape and not fitted:
            out.append((k, f"only used with model 'fit' or 'uniform' (this is a {model})"))
    hists = shape.get("hists") or []
    if len(hists) > 1 and "combine" not in shape:
        out.append(("combine", "required with several histograms: 'sum' (raw sum), 'unit' (each normalized to unit area "
                    "before the sum, so a high-rate histogram does not dominate) or 'weights' (with `weights`)"))
    if "combine" in shape:
        if shape["combine"] not in COMBINES:
            out.append(("combine", f"unknown combination {shape['combine']!r}, use {', '.join(COMBINES)}"))
        if not hists:
            out.append(("combine", "needs `hists`"))
        if shape["combine"] == "weights" and "weights" not in shape:
            out.append(("weights", "required by combine 'weights'"))
    if "weights" in shape:
        w = shape["weights"]
        if shape.get("combine") != "weights":
            out.append(("weights", "only used with combine 'weights'"))
        elif not (isinstance(w, list) and len(w) == len(hists) and all(
                isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0 for x in w)):
            out.append(("weights", f"expected {len(hists)} positive numbers, one per histogram of `hists`"))
    if model == "uniform":
        for k in ("function", "order", "params"):
            if k in shape:
                out.append((k, "not used by model 'uniform'"))
    if model == "fit":
        f = shape.get("function")
        if f is None:
            out.append(("function", f"required by model 'fit' (one of {', '.join(FIT_FUNCTIONS)})"))
        elif f not in FIT_FUNCTIONS:
            out.append(("function", f"unknown function {f!r}, use one of {', '.join(FIT_FUNCTIONS)} (a uniform shape is "
                        "model 'uniform')"))
        else:
            if "order" in shape and f not in ORDER_FUNCTIONS:
                out.append(("order", f"function '{f}' has no order (functions with an order: {', '.join(ORDER_FUNCTIONS)})"))
            names = function_params(f, shape.get("order"))
            for k in shape.get("params", {}):
                if k not in names:
                    out.append((f"params.{k}", f"function '{f}'" + (f" of order {shape['order']}" if "order" in shape else "")
                                + f" has no parameter {k!r} (has {', '.join(names) or 'none'})"))
    return out


def _check_shape(c, shape, path):
    if not c.keys(shape, path, optional=("model", "hists", "combine", "weights", "function", "order", "params", "binned",
                                         "fit_range", "fit_range_note", "sparse_fallback")):
        return
    for sub, msg in shape_problems(shape):
        c.error(f"{path}.{sub}", msg)
    if "hists" in shape and not (isinstance(shape["hists"], list) and shape["hists"]
                                 and all(isinstance(x, str) and x for x in shape["hists"])):
        c.error(f"{path}.hists", "expected a non-empty list of histogram paths (relative to Ana/Hist)")
    if "order" in shape and (isinstance(shape["order"], bool) or not isinstance(shape["order"], int) or shape["order"] < 0):
        c.error(f"{path}.order", "expected an integer >= 0")
    if "binned" in shape:
        c.boolean(shape["binned"], f"{path}.binned")
    if "fit_range" in shape:
        r = shape["fit_range"]
        if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in r)
                and r[0] < r[1]):
            c.error(f"{path}.fit_range", "expected [lo, hi] with lo < hi")
    if "fit_range_note" in shape:
        c.string(shape["fit_range_note"], f"{path}.fit_range_note")
    if "params" in shape:
        if not isinstance(shape["params"], dict):
            c.error(f"{path}.params", "expected an object {parameter: value or [init, lo, hi]}")
        else:
            for k, v in shape["params"].items():
                ok = (isinstance(v, (int, float)) and not isinstance(v, bool)) or (
                    isinstance(v, list) and len(v) in (2, 3) and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                                                       for x in v))
                if not ok:
                    c.error(f"{path}.params.{k}", "expected a number (fixed) or [init, lo, hi]")
    if "sparse_fallback" in shape:
        s = shape["sparse_fallback"]
        if shape.get("model", "template") != "fit":
            c.error(f"{path}.sparse_fallback", "only used with model 'fit'")
        elif c.keys(s, f"{path}.sparse_fallback", required=("min_filled_fraction", "model")):
            if c.number(s["min_filled_fraction"], f"{path}.sparse_fallback.min_filled_fraction") and not (
                    0. < s["min_filled_fraction"] <= 1.):
                c.error(f"{path}.sparse_fallback.min_filled_fraction", "expected a fraction in (0, 1]")
            if s["model"] != "uniform":
                c.error(f"{path}.sparse_fallback.model", "only 'uniform' is available")


def _check_rate(c, rate, path):
    if not c.keys(rate, path, required=("from",), optional=("window", "scale", "scale_from")):
        return
    f = rate["from"]
    if not (isinstance(f, list) and f and all(isinstance(x, str) and x for x in f)):
        c.error(f"{path}.from", "expected a non-empty list of histogram paths (relative to Ana/Hist), e.g. a control region")
    _check_window(c, rate.get("window"), f"{path}.window")
    if ("scale" in rate) == ("scale_from" in rate):
        c.error(path, "give exactly one of 'scale' (the explicit transfer factor SR/CR) and 'scale_from' (measure it from "
                "looser histograms)")
    if "scale" in rate:
        c.number(rate["scale"], f"{path}.scale", positive=True)
    if "scale_from" in rate:
        s = rate["scale_from"]
        if c.keys(s, f"{path}.scale_from", required=("numerator", "denominator"), optional=("window", "lnN")):
            for k in ("numerator", "denominator"):
                c.string(s[k], f"{path}.scale_from.{k}")
            _check_window(c, s.get("window"), f"{path}.scale_from.window")
            if "lnN" in s:
                c.string(s["lnN"], f"{path}.scale_from.lnN", name=True)


def _check_window(c, w, path):
    if w is not None and not (isinstance(w, list) and len(w) == 2 and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in w) and w[0] < w[1]):
        c.error(path, "expected [lo, hi] with lo < hi")


def _check_tail(c, t, path):
    if c.keys(t, path, required=("start", "truth", "response", "rel_error")):
        c.number(t["start"], f"{path}.start")
        c.string(t["truth"], f"{path}.truth")
        c.string(t["response"], f"{path}.response")
        c.number(t["rel_error"], f"{path}.rel_error", positive=True)


def _check_data(c, d, path, samples):
    if not c.keys(d, path, required=("source",), optional=("sample", "file", "hist", "model", "seed")):
        return
    src = d["source"]
    if src not in DATA_SOURCES:
        c.error(f"{path}.source", f"unknown data source {src!r}, use {', '.join(DATA_SOURCES)}")
        return
    need = {"asimov": (), "toy": ("seed",), "sample": ("sample",), "file": ("file",), "model": ("model",)}[src]
    allowed = need + {"sample": ("hist",), "file": ("hist",)}.get(src, ())
    for k in d:
        if k != "source" and k not in allowed:
            c.error(f"{path}.{k}", f"not used by the data source {src!r} (it takes {', '.join(allowed) or 'no keys'})")
    for k in need:
        if k not in d:
            c.error(f"{path}.{k}", f"required by the data source {src!r}")
    if "seed" in d and c.number(d["seed"], f"{path}.seed", nonneg=True) and d["seed"] != int(d["seed"]):
        c.error(f"{path}.seed", "expected an integer")
    for k in ("file", "model", "hist"):
        if k in d:
            c.string(d[k], f"{path}.{k}")
    if "sample" in d and c.string(d["sample"], f"{path}.sample") and d["sample"] not in samples:
        c.error(f"{path}.sample", f"unknown sample {d['sample']!r} (defined: {', '.join(samples) or 'none'})")


def _check_envelope(c, e, path):
    """The explicit settings of mu2ecombine.Envelope: families, absorbs, chisq_p_min and ftest_p_max are required."""
    if not c.keys(e, path, required=("families", "absorbs", "chisq_p_min", "ftest_p_max"),
                  optional=("name", "title", "enforce_ftest", "force_orders", "keep_all", "penalty", "starts")):
        return
    fams = e["families"]
    if not (isinstance(fams, dict) and fams):
        c.error(f"{path}.families", "expected a non-empty object {family: [min_order, max_order]}")
    else:
        for fam, orders in fams.items():
            if fam not in ENVELOPE_FAMILIES:
                c.error(f"{path}.families.{fam}", f"unknown family (available: {', '.join(ENVELOPE_FAMILIES)})")
            elif not (isinstance(orders, list) and len(orders) == 2 and all(isinstance(x, int) and not isinstance(x, bool)
                                                                           and x >= 0 for x in orders) and orders[0] <= orders[1]):
                c.error(f"{path}.families.{fam}", "expected [min_order, max_order] (integers, 0 <= min <= max)")
    c.strings(e["absorbs"], f"{path}.absorbs", allow_star=True)
    for k in ("chisq_p_min", "ftest_p_max"):
        if c.number(e[k], f"{path}.{k}", nonneg=True) and e[k] > 1:
            c.error(f"{path}.{k}", "a p-value threshold: expected 0 <= value <= 1")
    for k in ("name", "title"):
        if k in e:
            c.string(e[k], f"{path}.{k}", name=(k == "name"))
    for k in ("enforce_ftest", "keep_all"):
        if k in e:
            c.boolean(e[k], f"{path}.{k}")
    if "penalty" in e:
        c.number(e["penalty"], f"{path}.penalty", nonneg=True)
    if "starts" in e and c.number(e["starts"], f"{path}.starts", positive=True) and e["starts"] != int(e["starts"]):
        c.error(f"{path}.starts", "expected an integer")
    if "force_orders" in e:
        fo = e["force_orders"]
        if not (isinstance(fo, dict) and all(isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
                                             for k, v in fo.items())):
            c.error(f"{path}.force_orders", "expected an object {family: order}")


def _check_lnN(c, x, path, check_selection, all_procs, channels):
    """One lnN entry (uncertainties.lnN, counting.lnN); False if its keys are unusable."""
    if not c.keys(x, path, required=("name", "processes"), optional=("kappa", "up", "down", "channels"), v2=("group",)):
        return False
    c.string(x["name"], f"{path}.name", name=True)
    if "group" in x:
        c.string(x["group"], f"{path}.group", name=True)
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
    return True


def _check_counting(c, cnt, path, channels, check_selection, all_procs, rate_names):
    """The top-level `counting` block: the cut-and-count model written next to the shape model."""
    if not c.keys(cnt, path, optional=("enabled", "window", "dir", "drop_rate_params", "lnN")):
        return
    if "enabled" in cnt:
        c.boolean(cnt["enabled"], f"{path}.enabled")
    if "dir" in cnt and c.string(cnt["dir"], f"{path}.dir", name=True) and cnt["dir"] in ("shapes", "figures"):
        c.error(f"{path}.dir", "would clash with the shape model's own directories")
    if "window" in cnt:
        w = cnt["window"]
        specs = w if isinstance(w, dict) else {None: w}
        if isinstance(w, dict) and not w:
            c.error(f"{path}.window", "expected 'optimize', 'full', [lo, hi] or an object {channel: those}")
        for ch, spec in specs.items():
            wp = f"{path}.window" + (f".{ch}" if ch is not None else "")
            if ch is not None and ch not in channels:
                c.error(wp, f"unknown channel {ch!r} (defined: {', '.join(sorted(channels))})")
            if isinstance(spec, str):
                if spec not in COUNTING_WINDOWS:
                    c.error(wp, f"expected {' or '.join(repr(x) for x in COUNTING_WINDOWS)} or [lo, hi], got {spec!r}")
            elif isinstance(spec, list):
                if not (len(spec) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in spec)
                        and spec[0] < spec[1]):
                    c.error(wp, "expected [lo, hi] with lo < hi")
            else:
                c.error(wp, "expected 'optimize', 'full' or [lo, hi]")
    if "drop_rate_params" in cnt and c.strings(cnt["drop_rate_params"], f"{path}.drop_rate_params"):
        for n_ in _as_list(cnt["drop_rate_params"]):
            if n_ not in rate_names:
                c.error(f"{path}.drop_rate_params", f"unknown rate parameter {n_!r} (defined: {', '.join(sorted(rate_names)) or 'none'})")
    if "lnN" in cnt:
        if not isinstance(cnt["lnN"], list):
            c.error(f"{path}.lnN", "expected a list of lnN entries (they replace those of the same name)")
        else:
            seen = set()
            for i, x in enumerate(cnt["lnN"]):
                if _check_lnN(c, x, f"{path}.lnN[{i}]", check_selection, all_procs, channels):
                    if x["name"] in seen:
                        c.error(f"{path}.lnN[{i}]", f"duplicate uncertainty name {x['name']!r}")
                    seen.add(x["name"])


def _check_rate_fallback(c, r, path):
    if c.keys(r, path, required=("hists", "divide_by")):
        if not (isinstance(r["hists"], list) and r["hists"] and all(isinstance(x, str) and x for x in r["hists"])):
            c.error(f"{path}.hists", "expected a non-empty list of histogram paths")
        c.number(r["divide_by"], f"{path}.divide_by", positive=True)


def _nuisance_names(cfg, channels):
    """Nuisance names a group pattern can match: the lnN, shape_shift, variation and param names, and (if mc_stats is not
    switched off) the per-channel, per-process mcstat_<channel>_<process>."""
    u = cfg.get("uncertainties", {})
    names = []                                           # in declaration order (the order of a group's members)
    if isinstance(u, dict):
        for key in ("lnN", "shape_shift", "params"):
            names += [x["name"] for x in u.get(key, []) if isinstance(x, dict) and isinstance(x.get("name"), str)]
    for ch in channels.values():
        for p in ch.get("processes", []):
            if isinstance(p, dict):
                names += [v["name"] for v in p.get("variations", []) if isinstance(v, dict) and isinstance(v.get("name"), str)]
    for ch in channels.values():
        for p in ch.get("processes", []):
            if isinstance(p, dict) and isinstance(ch.get("name"), str):
                names.append(f"mcstat_{ch['name']}_{p.get('name', p.get('sample'))}")
        if isinstance(ch.get("envelope"), dict) and isinstance(ch.get("name"), str):
            names.append(f"mcstat_{ch['name']}_{ch['envelope'].get('name', ENVELOPE_NAME)}")
    return list(dict.fromkeys(names))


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
               allow_unused_inputs=None, npot_scale=1., poi_lo=None, poi_hi=None, workspace=None, binned=None,
               empty_process=None, shape={h: {} for h in SHAPE_OVERRIDES}, prior={}, envelope={}, data={}, data_model=None, counting=None,
               counting_window={})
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
            needs = NORM_KEYS[head][0]
            if cfg["schema"] != SCHEMA and head in V2_SAMPLE_OVERRIDES:
                raise ConfigError(f"override {key}: requires schema {SCHEMA!r}")
            if norm not in needs:
                raise ConfigError(f"override {key}: sample {tail!r} is normalized by '{norm}', "
                                  f"{head} applies to {' / '.join(repr(x) for x in needs)} samples")
            out[head][tail] = _number(value, key, positive=True)
        elif head == "lnN":
            if tail not in lnN:
                raise ConfigError(f"override {key}: unknown lnN uncertainty {tail!r} (defined: "
                                  f"{', '.join(sorted(lnN)) or 'none'})")
            out["lnN"][tail] = _number(value, key, positive=True)
        elif (head in SHAPE_OVERRIDES or head == "prior") and tail and cfg["schema"] != SCHEMA:
            raise ConfigError(f"override {key}: requires schema {SCHEMA!r}")
        elif head in SHAPE_OVERRIDES and tail:
            parts = tail.split(".")
            if len(parts) > 2:
                raise ConfigError(f"override {key}: use {head}.<channel>.<process> or {head}.<process>")
            ch, pn = (parts[0], parts[1]) if len(parts) == 2 else (None, parts[0])
            if ch is not None and ch not in channels:
                raise ConfigError(f"override {key}: unknown channel {ch!r} (defined: {', '.join(sorted(channels))})")
            if not any(pn == p.get("name", p["sample"]) for c in cfg["channels"] if ch in (None, c["name"])
                       for p in c["processes"]):
                raise ConfigError(f"override {key}: no process {pn!r}" + (f" in channel {ch!r}" if ch else ""))
            out["shape"][head][(ch, pn)] = _shape_override(head, value, key)
        elif head == "prior" and tail:
            names = {v["name"] for c in cfg["channels"] for p in c["processes"] for v in p.get("variations", [])} | {
                x["name"] for x in cfg.get("uncertainties", {}).get("shape_shift", [])}
            if tail not in names:
                raise ConfigError(f"override {key}: unknown shape nuisance {tail!r} (variations and shape_shifts: "
                                  f"{', '.join(sorted(names)) or 'none'})")
            if str(value) not in PRIORS:
                raise ConfigError(f"override {key}={value!r}: use {', '.join(PRIORS)}")
            out["prior"][tail] = str(value)
        elif not tail and key == "binned":
            out["binned"] = _boolean(value, key)
        elif head in ("envelope", "data", "data_model") and (not tail or head != "data_model"):
            if cfg["schema"] != SCHEMA:
                raise ConfigError(f"override {key}: requires schema {SCHEMA!r}")
            if tail and tail not in channels:
                raise ConfigError(f"override {key}: unknown channel {tail!r} (defined: {', '.join(sorted(channels))})")
            if head == "envelope":
                out["envelope"][tail or None] = _boolean(value, key)
            elif head == "data":
                out["data"][tail or None] = _parse_data_override(value, key, {s_ for s_ in samples})
            else:
                out["data_model"] = str(value)
        elif head == "counting" and not tail or head == "counting_window":
            if cfg["schema"] != SCHEMA:
                raise ConfigError(f"override {key}: requires schema {SCHEMA!r}")
            if head == "counting":
                out["counting"] = _boolean(value, key)
            else:
                if tail and tail not in channels:
                    raise ConfigError(f"override {key}: unknown channel {tail!r} (defined: {', '.join(sorted(channels))})")
                out["counting_window"][tail or None] = _counting_window(value, key)
        elif head in WINDOW_OVERRIDES:
            if tail and tail not in channels:
                raise ConfigError(f"override {key}: unknown channel {tail!r} (defined: {', '.join(sorted(channels))})")
            what = {"window_lo": "lo", "window_hi": "hi", "bin_width": "bin_width"}[head]
            out["window"][what][tail or None] = _number(value, key, positive=(what == "bin_width"))
        elif not tail and key in ("signal_scale", "livetime_scale"):
            out[key] = _number(value, key, nonneg=True)
        elif not tail and key == "npot_scale":
            out[key] = _number(value, key, positive=True)
        elif not tail and key in ("poi_lo", "poi_hi"):
            out[key] = _number(value, key)
        elif not tail and key == "workspace":
            out["workspace"] = _boolean(value, key)
        elif not tail and key == "empty_process":
            if str(value) not in EMPTY_PROCESS_MODES:
                raise ConfigError(f"override {key}: expected one of {', '.join(EMPTY_PROCESS_MODES)}, got {value!r}")
            out["empty_process"] = str(value)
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
                + [f"{w}[.<channel>]" for w in WINDOW_OVERRIDES] + ["counting_window[.<channel>]"] + list(GLOBAL_OVERRIDES) + [out["inputs_param"]]
            raise ConfigError(f"unknown override {key!r}; available: {', '.join(known)}")
    for c in cfg["channels"]:
        window = (c["observable"]["lo"], c["observable"]["hi"])
        for p in c["processes"]:
            pn = p.get("name", p["sample"])
            if any((c["name"], pn) in d or (None, pn) in d for d in out["shape"].values()):
                resolve_rate(p, out, c["name"], pn)
                resolve_tail(p, out, c["name"], pn)
                res = resolve_shape(p.get("shape"), out, c["name"], pn, window)
                for sub, msg in shape_problems(res):
                    raise ConfigError(f"overrides of channel {c['name']!r} process {pn!r}: {sub}: {msg}")
    for ch, on in out["envelope"].items():
        if on and not any("envelope" in c for c in cfg["channels"] if ch in (None, c["name"])):
            raise ConfigError(f"override envelope{'.' + ch if ch else ''}=1: " + (f"channel {ch!r} has" if ch else "no channel has")
                              + " no 'envelope' block")
    for (ch, pn), on in out["shape"]["tail"].items():
        if on and ch is None and not any("tail" in p for c in cfg["channels"] for p in c["processes"]
                                         if p.get("name", p["sample"]) == pn):
            raise ConfigError(f"override tail.{pn}=1: no channel has a 'tail' block for process {pn!r}")
    lo = out["poi_lo"] if out["poi_lo"] is not None else cfg.get("poi", {}).get("range", (0., 20.))[0]
    hi = out["poi_hi"] if out["poi_hi"] is not None else cfg.get("poi", {}).get("range", (0., 20.))[1]
    if lo >= hi and (out["poi_lo"] is not None or out["poi_hi"] is not None):
        raise ConfigError(f"override poi_lo/poi_hi: the POI range [{lo:g}, {hi:g}] is empty")
    return out


def _counting_window(value, key):
    """'optimize', 'full' or 'lo,hi' (also a [lo, hi] list) -> 'optimize' | 'full' | [lo, hi]."""
    if isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        text = str(value).strip()
        if text in COUNTING_WINDOWS:
            return text
        parts = [x for x in text.replace(":", ",").split(",") if x.strip()]
    try:
        lo, hi = (float(x) for x in parts)
    except ValueError:
        lo = hi = None
    if lo is None or not lo < hi:
        raise ConfigError(f"override {key}={value!r}: use {', '.join(COUNTING_WINDOWS)} or lo,hi (lo < hi)")
    return [lo, hi]


def _data_text(d):
    """The override text of a data block (inverse of _parse_data_override)."""
    src = d.get("source", "asimov")
    if src == "toy":
        return f"toy:{d['seed']}"
    if src in ("sample", "file", "model"):
        return f"{src}:{d[src]}" + (f":{d['hist']}" if d.get("hist") else "")
    return "asimov"


def _parse_data_override(value, key, samples):
    """The data source an override string names: asimov | toy[:seed] | sample:<name>[:<hist>] | file:<path>[:<hist>]
    (`model:<dir>` is also accepted; data_model=<dir> is the usual form)."""
    text = str(value).strip()
    kind, _, rest = text.partition(":")
    if kind == "asimov" and not rest:
        return {"source": "asimov"}
    if kind == "toy":
        try:
            seed = int(rest) if rest else DEFAULT_TOY_SEED
        except ValueError:
            raise ConfigError(f"override {key}={value!r}: the toy seed must be an integer (toy or toy:<seed>)") from None
        if seed < 0:
            raise ConfigError(f"override {key}={value!r}: the toy seed must be >= 0")
        return {"source": "toy", "seed": seed}
    if kind == "sample":
        name, _, hist = rest.partition(":")
        if name not in samples:
            raise ConfigError(f"override {key}={value!r}: unknown sample {name!r} (defined: {', '.join(sorted(samples))})")
        return dict({"source": "sample", "sample": name}, **({"hist": hist} if hist else {}))
    if kind in ("file", "model") and rest:
        path, _, hist = rest.partition(":") if kind == "file" else (rest, "", "")
        return dict({"source": kind, kind: path}, **({"hist": hist} if hist else {}))
    raise ConfigError(f"override {key}={value!r}: use asimov, toy[:<seed>], sample:<name>[:<hist>] or file:<path>[:<hist>] "
                      "(the histogram path may contain {channel})")


def _shape_override(head, value, key):
    if head == "binned":
        return _boolean(value, key)
    if head == "shape":
        if str(value) not in SHAPE_MODELS:
            raise ConfigError(f"override {key}={value!r}: use {', '.join(SHAPE_MODELS)}")
        return str(value)
    if head == "function":
        if str(value) not in FIT_FUNCTIONS:
            raise ConfigError(f"override {key}={value!r}: use one of {', '.join(FIT_FUNCTIONS)}")
        return str(value)
    if head == "order":
        x = _number(value, key, nonneg=True)
        if x != int(x):
            raise ConfigError(f"override {key}={value!r}: expected an integer")
        return int(x)
    if head in ("fit_range_lo", "fit_range_hi"):
        return _number(value, key)
    if head == "fit_range":
        if str(value) != "none":
            raise ConfigError(f"override {key}={value!r}: only 'none' (fit in the channel window); set the edges with "
                              "fit_range_lo / fit_range_hi")
        return None
    if head == "shape_combine":
        if str(value) not in COMBINES[:2]:
            raise ConfigError(f"override {key}={value!r}: use sum or unit (weights are set in the config)")
        return str(value)
    if head in ("rate_from", "tail"):
        return _boolean(value, key)
    if head == "rate_scale":
        return _number(value, key, positive=True)
    if head == "params":
        out = {}
        for item in str(value).split(";"):
            name, _, rest = item.partition("=")
            try:
                nums = [float(x) for x in rest.split(",")]
            except ValueError:
                nums = []
            if not name.strip() or len(nums) not in (1, 2, 3):
                raise ConfigError(f"override {key}={value!r}: use name=value or name=init,lo,hi, separated by ';'")
            out[name.strip()] = nums[0] if len(nums) == 1 else nums
        return out
    items = [x.strip() for x in str(value).split(",") if x.strip()]                 # shape_hists
    if not items:
        raise ConfigError(f"override {key}: give a comma-separated list of histogram paths")
    return items


_MISSING = object()


def resolve_shape(shape, ov, channel, process, window):
    """The shape dict of a process after the overrides `ov['shape']` / `ov['binned']` (parse_overrides): the config's
    `shape` (default: a template) with `shape.<ch>.<p>`, `function`, `order`, `fit_range_lo/hi`, `fit_range`, `shape_hists`
    and `binned` applied (the most specific key wins: <ch>.<p> over <p>). A new `function` clears `params` and `order`."""
    s = dict(shape or {})
    s.setdefault("model", "template")

    def get(head):
        d = ov["shape"].get(head, {})
        return d.get((channel, process), d.get((None, process), _MISSING))

    m = get("shape")
    if m is not _MISSING:
        s["model"] = m
        drop = {"template": ("function", "order", "params", "binned", "fit_range", "fit_range_note", "sparse_fallback"),
                "uniform": ("function", "order", "params"), "fit": ()}[m]
        for k in drop:
            s.pop(k, None)
    f = get("function")
    if f is not _MISSING:
        s["function"] = f
        for k in ("params", "order"):
            s.pop(k, None)
    o = get("order")
    if o is not _MISSING:
        s["order"] = o
    if get("fit_range") is None:
        s.pop("fit_range", None)
    for head, idx in (("fit_range_lo", 0), ("fit_range_hi", 1)):
        v = get(head)
        if v is not _MISSING:
            r = list(s.get("fit_range", window))
            r[idx] = v
            s["fit_range"] = r
    h = get("shape_hists")
    if h is not _MISSING:
        s["hists"] = h
        s.pop("weights", None)
        if s.get("combine") == "weights":
            s.pop("combine")
    cb_ = get("shape_combine")
    if cb_ is not _MISSING:
        s["combine"] = cb_
        s.pop("weights", None)
    pr = get("params")
    if pr is not _MISSING:
        s["params"] = {k: (list(v) if isinstance(v, list) else v) for k, v in pr.items()}
    if get("fit_range") is None or get("fit_range_lo") is not _MISSING or get("fit_range_hi") is not _MISSING:
        s.pop("fit_range_note", None)               # an overridden range is explicit, not the analysis' default
    b = get("binned")
    if b is _MISSING:
        b = ov["binned"]
    if b is not None and s["model"] in ("fit", "uniform"):
        s["binned"] = b
    return s


def resolve_rate(process, ov, channel, name):
    """The `rate` block of a process after the overrides `rate_from.<ch>.<p>=0/1` (switch the block off, or require it) and
    `rate_scale.<ch>.<p>` (an explicit transfer factor replacing `scale` / `scale_from`); None if the rate comes from the
    process histogram."""
    d = ov["shape"]

    def get(head):
        x = d.get(head, {})
        return x.get((channel, name), x.get((None, name), _MISSING))
    r = process.get("rate")
    on = get("rate_from")
    if on is False:
        return None
    if r is None:
        if on is True:
            raise ConfigError(f"override rate_from for channel {channel!r} process {name!r}: the process has no 'rate' block")
        if get("rate_scale") is not _MISSING:
            raise ConfigError(f"override rate_scale for channel {channel!r} process {name!r}: the process has no 'rate' block")
        return None
    s = get("rate_scale")
    if s is not _MISSING:
        r = {**{k: v for k, v in r.items() if k not in ("scale", "scale_from")}, "scale": s}
    return r


def resolve_tail(process, ov, channel, name):
    """The `tail` block of a process after the override `tail.<ch>.<p>=0/1` (0 switches it off, 1 requires it); None if the
    process histogram is used as it is.
    `tail.<p>=1` (all channels) requires a tail block in at least one channel."""
    d = ov["shape"].get("tail", {})
    on = d.get((channel, name), d.get((None, name), _MISSING))
    t = process.get("tail")
    if on is False:
        return None
    if t is None and on is True and (channel, name) in d:      # the <p>-only form skips the channels without a tail
        raise ConfigError(f"override tail for channel {channel!r} process {name!r}: the process has no 'tail' block")
    return t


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
    v2 = cfg["schema"] == SCHEMA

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
        elif method == "expected":
            knobs.append(_knob(f"expected.{n}", "float", norm["events"], "expected events of the full dataset (> 0)", f"sample {n}"))
        if v2:
            for head, what in (("ngen", "N(generated) of the dataset, replacing the Norm tree's count (> 0; must agree with it if "
                                        "that is available)"),
                               ("generated_livetime", "generated cosmic livetime in seconds, replacing the Norm tree's (> 0)"),
                               ("weight", "per-event weight of the 'weight' method (> 0)"),
                               ("spectrum_width", "width factor (e.g. Emax - Emin of a flat spectrum) multiplying the weight (> 0)"),
                               ("events", "events of the full dataset: the completeness events / events seen scales the "
                                          "histograms (> 0)")):
                methods, key = NORM_KEYS[head]
                if method in methods:
                    knobs.append(_knob(f"{head}.{n}", "float", norm.get(key), what, f"sample {n}"))

    channels = []
    for ch in cfg["channels"]:
        o = ch["observable"]
        channels.append(dict(name=ch["name"], hist=ch["hist"], observable=o["name"], window=[o["lo"], o["hi"]],
                             bin_width=o["bin_width"], fixed_window=bool(ch.get("fixed_window", False)),
                             blind=ch.get("blind"), data=ch.get("data", {"source": "asimov"}),
                             envelope=ch.get("envelope"),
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
    ngens = [s["name"] for s in samples if s["normalization"] == "ngen"]
    if ngens:
        knobs.append(_knob("npot_scale", "float", 1., "multiplies the POT of every 'ngen' sample (> 0), e.g. 1BB -> 2BB "
                           "exposure", "samples " + ", ".join(ngens)))
    prange = cfg.get("poi", {}).get("range", [0., 20.])
    knobs.append(_knob("poi_lo", "float", prange[0], "lower end of the signal-strength range", "model"))
    knobs.append(_knob("poi_hi", "float", prange[1], "upper end of the signal-strength range", "model"))
    knobs.append(_knob("empty_process", "str", cfg.get("empty_process", "drop"), "a background with no MC entries (or no "
                       "positive yield) in a channel after cuts is dropped with a warning (drop) or fails the build (error)",
                       "model", choices=list(EMPTY_PROCESS_MODES)))
    knobs.append(_knob("workspace", "bool", bool(cfg.get("workspace", False)), "write template channels as workspaces too",
                       "model"))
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
    multi = {}
    for chc in cfg["channels"]:
        for p in chc["processes"]:
            multi.setdefault(p.get("name", p["sample"]), []).append(chc)
    for chc in (cfg["channels"] if v2 else []):
        o = chc["observable"]
        for p in chc["processes"]:
            pn, sh = p.get("name", p["sample"]), p.get("shape", {})
            where = f"{chc['name']}.{pn}"
            keys = [(where, f"process {pn} in channel {chc['name']}", chc)]
            if len(multi[pn]) > 1 and chc is multi[pn][0]:
                keys.append((pn, f"process {pn} in every channel", None))
            for key, touches, only in keys:
                model_ = sh.get("model", "template")
                fr = sh.get("fit_range")
                knobs.append(_knob(f"shape.{key}", "str", model_, "shape model: template, fit (a predefined function) or "
                                   "uniform", touches, choices=list(SHAPE_MODELS)))
                knobs.append(_knob(f"function.{key}", "str", sh.get("function"), "function of a fitted shape (one of "
                                   + ", ".join(FIT_FUNCTIONS) + "); clears params and order", touches))
                knobs.append(_knob(f"order.{key}", "int", sh.get("order"), "order of chebychev/bernstein/exp_poly/endpoint",
                                   touches))
                knobs.append(_knob(f"fit_range_lo.{key}", "float", fr[0] if fr else None, "lower edge of the shape fit range "
                                   "(may lie below the window, in whole bins)", touches))
                knobs.append(_knob(f"fit_range_hi.{key}", "float", fr[1] if fr else None, "upper edge of the shape fit range",
                                   touches))
                knobs.append(_knob(f"fit_range.{key}", "str", None, "'none': fit in the channel window", touches))
                knobs.append(_knob(f"shape_hists.{key}", "str", ",".join(sh["hists"]) if sh.get("hists") else None,
                                   "comma-separated histograms the shape comes from (summed; the rate stays the process "
                                   "histogram)", touches))
                knobs.append(_knob(f"shape_combine.{key}", "str", sh.get("combine"), "how several shape histograms are combined: "
                                   "sum (raw sum) or unit (each normalized to unit area); 'weights' are set in the config",
                                   touches, choices=list(COMBINES[:2])))
                knobs.append(_knob(f"params.{key}", "str", None, "parameters of the fitted function: name=value (fixed) or "
                                   "name=init,lo,hi (floating), separated by ';'; e.g. 'mean=105;sigma=0.3,0.1,1'", touches))
                if "rate" in p:
                    r_ = p["rate"]
                    knobs.append(_knob(f"rate_from.{key}", "bool", True, f"the rate is the transfer factor times the window integral "
                                       f"of {', '.join(r_['from'])} (0: the process histogram's own integral)", touches))
                    knobs.append(_knob(f"rate_scale.{key}", "float", r_.get("scale"), "explicit transfer factor of the control-region "
                                       "rate (replaces `scale` / `scale_from`)", touches))
                if "tail" in p:
                    t = p["tail"]
                    knobs.append(_knob(f"tail.{key}", "bool", True, f"the DIO-like tail above {t['start']:g} comes from the "
                                       f"convolution of {t['truth']} with {t['response']} (0: the process histogram as it is)",
                                       touches))
                knobs.append(_knob(f"binned.{key}", "bool", sh.get("binned") if "binned" in sh else None,
                                   "a fitted shape is used binned (no MC bin fluctuations) or unbinned (PDF in the workspace)",
                                   touches))
    if v2:
        enved = [c_["name"] for c_ in cfg["channels"] if "envelope" in c_]
        for cn in enved:
            knobs.append(_knob(f"envelope.{cn}", "bool", True, "the background envelope (discrete profiling over function "
                               "families, fit to the sidebands of the data) absorbs the channel's backgrounds; 0 builds the "
                               "channel from the process shapes alone", f"channel {cn}"))
        if enved:
            knobs.append(_knob("envelope", "bool", True, "envelope=0/1 for every channel with an envelope block that has no "
                               "envelope.<ch> of its own", "channels " + ", ".join(enved)))
        dnames = [c_["name"] for c_ in cfg["channels"]]
        for cn in dnames:
            d_ = next(c_ for c_ in cfg["channels"] if c_["name"] == cn).get("data", {"source": "asimov"})
            knobs.append(_knob(f"data.{cn}", "str", _data_text(d_), "data of the channel: asimov (the expected backgrounds), "
                               "toy[:<seed>] (them Poisson-fluctuated), sample:<name>[:<hist>] (a config sample's "
                               "histogram, e.g. the data), file:<path>[:<hist>] (a ROOT file; {channel} is replaced)",
                               f"channel {cn}"))
        knobs.append(_knob("data", "str", None, "data of every channel that has no data.<ch>: asimov, toy[:<seed>], "
                           "sample:<name>[:<hist>] or file:<path>[:<hist>] (the channel's own data block when unset)",
                           "all channels"))
        knobs.append(_knob("data_model", "str", None, "directory of a model written by this tool or build_model.py: the data_obs "
                           "of each channel is taken from it (wins over data); the channels must exist there", "all channels"))
        knobs.append(_knob("binned", "bool", None, "binned=0/1 for every fitted shape without its own binned.<ch>.<p>",
                           "all fits"))
        cnt = cfg.get("counting")
        knobs.append(_knob("counting", "bool", bool(cnt is not None and cnt.get("enabled", True)),
                           "write the cut-and-count model next to the shape model (<out>/" + (cnt or {}).get("dir", COUNTING_DIR)
                           + "): one bin per channel in the S/sqrt(S+B)-optimal or given window, shape uncertainties as lnN "
                           "(counting=1 without a 'counting' block uses the defaults)", "counting model"))
        gw = (cnt or {}).get("window")
        knobs.append(_knob("counting_window", "str", gw if isinstance(gw, (str, list)) else None,
                           "window of every channel's counting model that has no counting_window.<ch>: optimize, full or lo,hi "
                           "(default: optimize in channels with a signal, the full range in the others)", "counting model"))
        for cn in dnames:
            cw = gw.get(cn) if isinstance(gw, dict) else None
            knobs.append(_knob(f"counting_window.{cn}", "str", cw, "window of the counting model in this channel: optimize, full "
                               "or lo,hi (edges are moved to the nearest bin edges)", f"channel {cn}"))
    vnames = sorted({v["name"] for c in cfg["channels"] for p in c["processes"] for v in p.get("variations", [])}
                    | {x["name"] for x in unc.get("shape_shift", [])})
    free = set(unc.get("unconstrained", [])) if isinstance(unc.get("unconstrained", []), list) else {unc["unconstrained"]}
    for n in (vnames if v2 else []):
        knobs.append(_knob(f"prior.{n}", "str", "free" if n in free else "constrained",
                           "prior of the shape nuisance: off (not in the model), constrained (unit Gaussian) or free (flat)",
                           f"nuisance {n}", choices=list(PRIORS)))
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
                         rate_params=[dict(name=x["name"], init=x.get("init"), range=x.get("range"), frozen=bool(x.get("frozen", False)))
                                      for x in cfg.get("rate_params", [])],
                         params=[dict(name=x["name"], mean=x.get("mean", 0.), sigma=x["sigma"]) for x in unc.get("params", [])],
                         groups={g: _as_list(v) for g, v in cfg.get("groups", {}).items()},
                         scale_params=cfg.get("scale_params"), counting=cfg.get("counting"))
    return dict(schema=cfg["schema"], name=cfg["name"], problems=[], samples=samples, channels=channels, uncertainties=uncertainties,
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


def _completeness(mc, name, files, events):
    """Factor events / (events the analyzer saw in `files`): the histograms of a partly processed dataset are scaled up to
    the full dataset's `events` (as mu2ecombine.Sample does with expected_events). 1 if `events` is None."""
    if events is None:
        return 1.
    seen = 0
    for f in files:
        n = f.events_seen()
        if n is None:
            raise mc.InputError(f"{f.path} has no Norm tree, so the completeness 'events' cannot be computed")
        seen += n
    if seen <= 0:
        raise mc.InputError("the Norm trees report no events seen")
    factor = float(events) / seen
    if factor < 1. - 1e-9:
        print(f"WARNING: sample '{name}': {seen} events seen but {events:.0f} stated in the dataset; check 'events'",
              file=sys.stderr)
    return factor


def _explicit_count(mc, name, files, mode, total, count, kind, events):
    """[(file, weight)] for an explicit N(gen) / generated livetime `count` (the config states it because the Norm tree has
    none). Rule: if every file's Norm tree has a usable count (ngen_ok / live_ok), their sum must agree with the explicit
    number to 1e-6 (relative), else it is an error: nothing silently wins. `events` adds the completeness."""
    if mode == "parts" and len(files) > 1:
        raise ConfigError(f"sample '{name}': an explicit {kind} is the total of all the files; use files_mode 'pooled'")
    attr, flag = ("ngen", "ngen_ok") if kind == "ngen" else ("livetime", "live_ok")
    norms = [f.norm() for f in files]
    if all(c is not None and getattr(c, flag) for c in norms):
        tree = sum(getattr(c, attr) for c in norms)
        if abs(tree / count - 1.) > 1e-6:
            raise ConfigError(f"sample '{name}': the stated {kind} {count:.10g} disagrees with the Norm tree's "
                              f"{tree:.10g} (the Norm count is usable here, so the two must agree): remove the stated "
                              "number to use the tree, or fix it")
    factor = _completeness(mc, name, files, events)
    return [(f, total / count * factor) for f in files], dict(source="config", count=count, completeness=factor)


def _norm_weights(mc, name, sample, ov, files):
    """([(Mu2eEvtAnaFile, weight)], detail) for the sample from its normalization: N(gen) / livetime from the Norm trees, or
    the explicit numbers of the config (`ngen`, `generated_livetime`, `weight`, with the completeness `events`)."""
    n = sample["normalization"]
    method = n["method"]
    mode = sample.get("files_mode", "parts" if method == "livetime" else "pooled")
    num = lambda key, default=None: ov[key].get(name, n.get(key, default))       # noqa: E731
    try:
        if method == "expected":
            f = files[0]
            expected = ov["expected"].get(name, n["events"])
            s = mc.Sample(f, expected_events=expected, name=name)
            return [(f, s.weight)], dict(source="config")
        if method == "weight":
            factor = _completeness(mc, name, files, num("events"))
            return [(f, num("weight") * factor) for f in files], dict(source="config", completeness=factor)
        if method == "ngen":
            total = num("npot") * ov["npot_scale"] * num("rate") * num("spectrum_width", 1.)
            count = num("ngen")
            getter = lambda f: f.generated()                                          # noqa: E731
        else:
            total = num("exposure")
            count = num("generated_livetime")
            getter = lambda f: f.livetime()                                           # noqa: E731
        if count is not None:
            return _explicit_count(mc, name, files, mode, total, count, "ngen" if method == "ngen" else "livetime",
                                   num("events"))
        if num("events") is not None:
            raise ConfigError(f"sample '{name}': 'events' (completeness) needs an explicit "
                              f"{'ngen' if method == 'ngen' else 'generated_livetime'}")
        if mode == "pooled":
            denom = sum(getter(f) for f in files)
            return [(f, total / denom) for f in files], dict(source="norm tree", count=denom)
        return [(f, total / getter(f)) for f in files], dict(source="norm tree")
    except mc.InputError as e:
        raise ConfigError(f"sample '{name}' ({method} normalization): {e}. Nothing is estimated in its place; fix the "
                          "input, state the count in the normalization block ('ngen', 'generated_livetime' or method "
                          "'weight') or the expected events with method 'expected'") from None


def _window_yield(h, lo, hi):
    eps = 1e-9 * (hi - lo)
    return float(h.Integral(h.FindBin(lo + eps), h.FindBin(hi - eps)))


def resolve_data(channel, ov):
    """The data source of a channel (a dict with `source`) after the overrides: data_model=<dir> (every channel) wins, then
    data.<channel>, data, then the channel's own `data` block; Asimov data if none."""
    if ov["data_model"] is not None:
        return {"source": "model", "model": ov["data_model"]}
    d = ov["data"]
    if channel["name"] in d:
        return d[channel["name"]]
    if None in d:
        return d[None]
    return channel.get("data", {"source": "asimov"})


def resolve_envelope(channel, ov):
    """The `envelope` block of a channel after the overrides envelope.<channel>=0/1 and envelope=0/1 (0 removes it); None if
    the channel has none (or it is switched off)."""
    e = channel.get("envelope")
    d = ov["envelope"]
    on = d.get(channel["name"], d.get(None, _MISSING))
    return None if on is False else e


def _toy_data(cfg, ov, overrides):
    """{channel: TH1} of the background-only pseudo-data of the channels whose data source is `toy`: the expected backgrounds
    of a model without envelopes, Poisson-fluctuated bin by bin (one random generator per seed, channels in order)."""
    import numpy as np
    import mu2ecombine as mc

    toys = [(c["name"], resolve_data(c, ov)["seed"]) for c in cfg["channels"] if resolve_data(c, ov)["source"] == "toy"]
    if not toys:
        return {}
    model, _ = _make_model(cfg, ov, overrides, envelope=False, read_data=False)
    rngs, out = {}, {}
    for name, r in model.build().items():
        seed = dict(toys).get(name)
        if seed is None:
            continue
        rng = rngs.setdefault(seed, np.random.default_rng(seed))
        bkg = sum(r.expected[p] for p in r.expected if not r.channel.processes[p].signal)
        out[name] = mc.hist.make(r.channel.edges, rng.poisson(bkg).astype(float), None, "data_obs")
        print(f"  {name}: toy data (seed {seed}), {out[name].Integral():.0f} events for {bkg.sum():.1f} expected")
    return out


def _file_hist(mc, path, hist):
    """A detached TH1D of `hist` (a path inside a plain ROOT file, or a Mu2eEvtAna histogram path under its Hist directory)."""
    h = mc.inputs.open_root_file(path).Get(hist)
    if h and mc.hist.is_th1(h):
        return mc.hist.copy(h, name="data_obs")
    try:
        return mc.hist.copy(mc.Mu2eEvtAnaFile(path).hist(hist), name="data_obs")
    except mc.InputError as e:
        raise ConfigError(f"data file {path}: no histogram '{hist}' ({e})") from None


def _model_data(mc, model_dir, channel):
    """The data (data_obs) of a channel of a model written by mu2ecombine, as a TH1D: the histogram of a binned channel, or the
    data set of the workspace."""
    import numpy as np
    try:
        with open(os.path.join(model_dir, "model.json")) as f:
            info = json.load(f)["channels"]
    except (OSError, ValueError, KeyError):
        raise ConfigError(f"data model {model_dir}: no readable model.json") from None
    if channel not in info:
        raise ConfigError(f"data model {model_dir}: channel {channel!r} is not in the model (channels: {', '.join(info)})")
    f = mc.inputs.open_root_file(os.path.join(model_dir, "shapes", f"{channel}.root"))
    if info[channel]["mode"] == "binned":
        h = f.Get("data_obs")
        if not h:
            raise ConfigError(f"data model {model_dir}: no data_obs in shapes/{channel}.root")
        return mc.hist.copy(h, name="data_obs")
    data = f.Get("w").data(f"{channel}_data_obs")
    values = np.array([(data.get(i), data.weight())[1] for i in range(data.numEntries())])
    return mc.hist.make(np.array(info[channel]["observable"]["edges"]), values, values, "data_obs")


def make_model(config, **overrides):
    """Build the mu2ecombine Model from a config (path or dict) and flat overrides. Returns (model, info) where info
    holds the expected yields per channel and process in the channel window, the sample weights and the applied
    overrides. Reads the histogram and Norm trees of the files; raises ConfigError for any problem."""
    cfg = load_config(config)
    ov = parse_overrides(cfg, overrides)
    return _make_model(cfg, ov, overrides, toys=_toy_data(cfg, ov, overrides))


def sample_parts(cfg, ov, hist_dir=""):
    """(enabled, parts, details) of a loaded config and parsed overrides: {sample: enabled}, {sample: [(Mu2eEvtAnaFile,
    weight)]} (the weight of every file is its normalization times the sample's scale factor) and {sample: normalization
    detail}, for the enabled samples. Reads the Norm trees; raises ConfigError (nothing is estimated for a missing count)."""
    import mu2ecombine as mc

    # samples: enabled ones, with their file objects, per-part weights and total scale factor
    enabled, parts, details = {s["name"]: ov["enable"].get(s["name"], s.get("enabled", True)) for s in cfg["samples"]}, {}, {}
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
        weights, details[name] = _norm_weights(mc, name, s, ov, files)
        factor = ov["scale"].get(name, s.get("scale", 1.))
        if s.get("signal", False):
            factor *= ov["signal_scale"]
        if s["normalization"]["method"] == "livetime":
            factor *= ov["livetime_scale"]
        parts[name] = [(f, w * factor) for f, w in weights]
        details[name]["factor"] = factor
    return enabled, parts, details


_HIST_DIR_RE = re.compile(r"(trk|trs|sys|evt|crv)_\d+")
_HIST_PATH_RE = re.compile(r"(?:trk|trs|sys|evt|crv)_\d+/\S+")
_FREE_TEXT_KEYS = {"description", "card_comments", "figure_label", "fit_range_note", "title", "comment", "comments", "note"}


def _hist_dir_of(path, where):
    """The Ana/Hist directory of a histogram path ('trk_75/obs' -> 'trk_75'); anything else is an error."""
    head = path.split("/", 1)[0] if "/" in path and not path.startswith("/") else None
    if head is None or not _HIST_DIR_RE.fullmatch(head):
        raise ConfigError(f"{where}: cannot tell which histogram directory of the file '{path}' is in (expected "
                          "'<trk|trs|sys|evt|crv>_<set>/<name>' relative to Ana/Hist)")
    return head


def _path_strings(x, key=None):
    if isinstance(x, str):
        if key not in _FREE_TEXT_KEYS and _HIST_PATH_RE.fullmatch(x):
            yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from _path_strings(v, k)
    elif isinstance(x, list):
        for v in x:
            yield from _path_strings(v, key)


def config_hist_dirs(cfg, overrides=None):
    """{sample name: sorted Ana/Hist directories} that building the model of `cfg` (a loaded config) reads from that
    sample's files: the histogram path of every process (and its shape `hists`, `tail` truth/response, `rate` sources,
    `rate_fallback`, variations: `up`/`down` paths and `sys_<set>` of the Mu2eEvtAna systematics) after the `overrides`
    (flat key -> value as for `build`), and the histogram of a data channel fed from a sample. Samples that are disabled
    by the config or the overrides are left out; the others appear even if they read nothing.
    Raises ConfigError for a reference whose directory cannot be derived (a path that does not start with
    '<trk|trs|sys|evt|crv>_<set>/') and for a histogram path anywhere in the config that this function did not account
    for (so a new schema key cannot silently lose its directory)."""
    ov = parse_overrides(cfg, dict(overrides or {}))
    enabled = {s["name"]: ov["enable"].get(s["name"], s.get("enabled", True)) for s in cfg["samples"]}
    found = {s["name"]: set() for s in cfg["samples"]}
    seen = set()          # every path of every sample (enabled or not): the completeness check below

    def add(sample, path, where):
        seen.add(path)
        found[sample].add(_hist_dir_of(path, where))

    for chc in cfg["channels"]:
        cname = chc["name"]
        o = chc["observable"]
        seen.add(chc["hist"])
        if "hist" in (chc.get("data") or {}):
            seen.add(chc["data"]["hist"])
        dspec = resolve_data(chc, ov)
        if dspec.get("source") == "sample":
            hp = dspec.get("hist", chc["hist"]).replace("{channel}", cname)
            add(dspec["sample"], hp, f"channel '{cname}' data")
        for p in chc["processes"]:
            sname, pname = p["sample"], p.get("name", p["sample"])
            where = f"channel '{cname}' process '{pname}'"
            add(sname, p.get("hist", chc["hist"]), where)
            tail = resolve_tail(p, ov, cname, pname)
            if tail is not None:
                for k in ("truth", "response"):
                    add(sname, tail[k], f"{where} tail.{k}")
            for h in resolve_shape(p.get("shape"), ov, cname, pname, (o["lo"], o["hi"])).get("hists") or []:
                add(sname, h, f"{where} shape.hists")
            rate = resolve_rate(p, ov, cname, pname)
            if rate is not None:
                for h in rate["from"]:
                    add(sname, h, f"{where} rate.from")
                sf = rate.get("scale_from")
                if sf:
                    for k in ("numerator", "denominator"):
                        add(sname, sf[k], f"{where} rate.scale_from.{k}")
            for h in (p.get("rate_fallback") or {}).get("hists", []):
                add(sname, h, f"{where} rate_fallback")
            for v in p.get("variations", []):
                if ov["prior"].get(v["name"]) == "off":
                    continue
                if "systematic" in v:
                    for s_ in (v["sets"] if "sets" in v else [v["set"]]):
                        found[sname].add(f"sys_{s_}")
                else:
                    for k in ("up", "down"):
                        add(sname, v[k], f"{where} variation '{v['name']}' {k}")
    # completeness: a hist path anywhere else in the config would be missed by the walk above. Paths of switched-off
    # blocks (tail=0, prior off, ...) are not collected but are known: they only need to be paths of this config's blocks
    for path in _path_strings(cfg):
        if path not in seen and not _in_known_block(cfg, path):
            raise ConfigError(f"the config has the histogram path '{path}' in a place whose use of a histogram directory is "
                              "unknown to config_hist_dirs: refusing to guess which directories a minimal file needs "
                              "(add the key to config_hist_dirs, or keep='all')")
    return {n: sorted(d) for n, d in found.items() if enabled[n]}


def _in_known_block(cfg, path):
    """True if `path` is in a block that config_hist_dirs interprets (and may have switched off by an override)."""
    for chc in cfg["channels"]:
        for p in chc["processes"]:
            blocks = [(p.get("tail") or {}).get(k) for k in ("truth", "response")]
            blocks += list((p.get("shape") or {}).get("hists", []))
            r = p.get("rate") or {}
            blocks += list(r.get("from", [])) + [(r.get("scale_from") or {}).get(k) for k in ("numerator", "denominator")]
            blocks += list((p.get("rate_fallback") or {}).get("hists", []))
            blocks += [v.get(k) for v in p.get("variations", []) for k in ("up", "down")]
            if path in blocks:
                return True
    return False


def _make_model(cfg, ov, overrides, envelope=True, read_data=True, toys=None):
    """make_model for a loaded config and parsed overrides. envelope=False leaves out the envelope processes and
    read_data=False the data of every channel (the pass that draws the toy data)."""
    import mu2ecombine as mc

    hist_dir = ov["hist_dir"] if ov["hist_dir"] is not None else cfg.get("hist_dir", "")
    hist_dir = os.path.expandvars(os.path.expanduser(hist_dir)) if hist_dir else ""

    enabled, parts, details = sample_parts(cfg, ov, hist_dir)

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
    prange = list(poi.get("range", (0., 20.)))
    if ov["poi_lo"] is not None:
        prange[0] = ov["poi_lo"]
    if ov["poi_hi"] is not None:
        prange[1] = ov["poi_hi"]
    workspace = ov["workspace"] if ov["workspace"] is not None else cfg.get("workspace", False)
    model = mc.Model(cfg["name"], poi_range=tuple(prange), workspace=workspace)
    info = {"name": cfg["name"], "schema": cfg["schema"], "channels": {}, "samples": {}, "overrides": _flat(overrides),
            "enabled": enabled}
    if "reference" in poi:
        info["poi_reference"] = poi["reference"]
    for name, plist in parts.items():
        info["samples"][name] = {"weights": [{"file": f.path, "weight": w} for f, w in plist],
                                 "normalization": details[name]}

    signals = {s["name"] for s in cfg["samples"] if s.get("signal", False)}
    empty_mode = ov["empty_process"] if ov["empty_process"] is not None else cfg.get("empty_process", "drop")
    empties = info["empty_processes"] = []      # processes dropped by the builder (empty_process=drop)
    narrowed = info["narrowed_fit_ranges"] = []   # fit ranges narrowed to the window (no shape entries beyond it)
    overview, windows, tf_lnN = [], {}, []
    cc_inputs = {}                  # {channel: {process: rate histogram}}: the MC errors of the counting model's yields
    enames = set()                  # the envelope processes of the model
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
        dspec = resolve_data(chc, ov)
        data, ddetail = None, dict(dspec)
        if read_data and dspec["source"] != "asimov":
            hpath = dspec.get("hist", chc["hist"]).replace("{channel}", chc["name"])
            if dspec["source"] == "toy":
                data = toys[chc["name"]]
            elif dspec["source"] == "sample":
                if not enabled.get(dspec["sample"], False):
                    raise ConfigError(f"channel '{chc['name']}': the data sample '{dspec['sample']}' is not enabled")
                data = summed(dspec["sample"], lambda f: f.hist(hpath), hpath)
            elif dspec["source"] == "file":
                data = _file_hist(mc, _resolve(os.path.expandvars(dspec["file"].replace("{channel}", chc["name"])), hist_dir), hpath)
            else:
                data = _model_data(mc, os.path.expandvars(dspec["model"]), chc["name"])
        ch = model.channel(chc["name"], obs, data=data, blind=chc.get("blind"), title=chc.get("title"))
        if data is not None:
            try:
                ddetail["integral"] = float(mc.hist.rebin_to(data, ch.edges).Integral())       # events in the window
            except mc.HistError as e:
                raise ConfigError(f"channel '{chc['name']}' data: {e}") from None
        windows[chc["name"]] = (win["lo"], win["hi"], o.get("title") or o["name"])
        yields = info["channels"][chc["name"]] = {"window": [win["lo"], win["hi"]], "bin_width": win["bin_width"],
                                                  "yields": {}, "data": ddetail}
        for p in chc["processes"]:
            sname = p["sample"]
            if not enabled[sname]:
                continue
            pname = p.get("name", sname)
            hpath = p.get("hist", chc["hist"])
            nominal = summed(sname, lambda f: f.hist(hpath), hpath)
            tail = resolve_tail(p, ov, chc["name"], pname)
            tail_detail = None
            if tail is not None:
                nominal, tail_detail = _replace_tail(mc, f"channel '{chc['name']}' process '{pname}'", tail, nominal, win, obs,
                                                     lambda hp, sname=sname: summed(sname, lambda f: f.hist(hp), hp))
            res = resolve_shape(p.get("shape"), ov, chc["name"], pname, (win["lo"], win["hi"]))
            where = f"channel '{chc['name']}' process '{pname}'"
            if tail_detail and tail_detail["applied"] and "fit_range" in res and (
                    res["fit_range"][0] < win["lo"] or res["fit_range"][1] > win["hi"]):
                raise ConfigError(f"{where}: a fit range beyond the window needs the process without 'tail' (the tail "
                                  "replacement covers the window only): set tail.<channel>.<process>=0")
            read = lambda paths, sname=sname: _sum([summed(sname, lambda f, pp=pp: f.hist(pp), pp) for pp in paths])  # noqa: E731
            rate_h, rate_value, rate_detail, rate_lnN = _rate_source(
                mc, where, read, resolve_rate(p, ov, chc["name"], pname), p.get("rate_fallback"), nominal, win, obs)
            raw_shape = [summed(sname, lambda f, hp=hp: f.hist(hp), hp) for hp in res["hists"]] if res.get("hists") else None
            reason, no_ext = _empty_reason(mc, res, nominal, raw_shape, rate_h, rate_value, win, obs)
            if no_ext:
                what = (f"the shape histograms {res.get('hists') or ['of the process']} have no entries in the fit range "
                        f"{res['fit_range'][0]:g}-{res['fit_range'][1]:g} beyond the window {win['lo']:g}-{win['hi']:g}")
                if empty_mode == "error":
                    raise ConfigError(f"{where}: {what}: take the shape from histograms without the window's cut (shape.hists), "
                                      "fit in the window, or set empty_process=drop to fit in the window with a warning")
                res = dict(res, fit_range=(win["lo"], win["hi"]))      # narrowed to the window: the entries there are fitted
                narrowed.append(dict(channel=chc["name"], process=pname, reason=what + "; the fit range was narrowed to the window",
                                     fit_range=[win["lo"], win["hi"]]))
            if reason is not None:
                if sname in signals:
                    raise ConfigError(f"{where}: the signal process is empty after the cuts ({reason}): there is nothing to set "
                                      "a limit on")
                if empty_mode == "error":
                    raise ConfigError(f"{where}: empty after the cuts ({reason}); set empty_process=drop to remove such "
                                      "processes from the model with a warning")
                empties.append(dict(channel=chc["name"], process=pname, reason=reason, source="config_builder"))
                continue                    # no histograms, variations or lnN of a dropped process reach the model
            for lname, kappa in rate_lnN:
                tf_lnN.append((lname, kappa, pname, chc["name"]))
            variations = {}
            for v in p.get("variations", []):
                if ov["prior"].get(v["name"]) == "off":
                    continue                                   # prior.<name>=off: the nuisance is not in the model
                if "systematic" in v:
                    sysname, vh = v["systematic"], v.get("hist", "obs")
                    sets = v["sets"] if "sets" in v else [v["set"]]
                    try:
                        up = _sum([summed(sname, lambda f: f.variation(sysname, s_, vh)[0], f"{sysname} up") for s_ in sets])
                        down = _sum([summed(sname, lambda f: f.variation(sysname, s_, vh)[1], f"{sysname} down") for s_ in sets])
                    except mc.InputError as e:
                        raise ConfigError(f"sample '{sname}' variation '{v['name']}': {e}") from None
                else:
                    up = summed(sname, lambda f: f.hist(v["up"]), v["up"])
                    down = summed(sname, lambda f: f.hist(v["down"]), v["down"])
                variations[v["name"]] = (up, down, v.get("mode", "shape"))
            shape, treatment = _make_shape(mc, where, res, rate_h, raw_shape, variations, win, obs, o.get("title"), rate_value)
            treatment["hist"] = hpath
            if tail_detail is not None:
                treatment["tail"] = tail_detail
            if rate_detail:
                treatment["rate"] = rate_detail
            info["channels"][chc["name"]].setdefault("treatment", {})[pname] = treatment
            if "fit_range" in treatment and treatment["model"] in ("fit", "uniform"):
                info.setdefault("shape_ranges", []).append(dict(channel=chc["name"], process=pname, range=treatment["fit_range"],
                                                                note=res.get("fit_range_note"), unit=treatment["unit"]))
            try:
                ch.add(pname, shape, signal=sname in signals, title=_title(cfg, sname), color=_sample(cfg, sname).get("color"))
            except (mc.ModelError, ValueError) as e:
                raise ConfigError(f"{where}: {e}") from None
            cc_inputs.setdefault(chc["name"], {})[pname] = rate_h
            overview.append(dict(channel=chc["name"], process=pname, signal=sname in signals, title=_title(cfg, sname) or pname,
                                 hist=rate_h.Clone(f"_ov_{chc['name']}_{pname}"), color=ch.processes[pname].color))
            yields["yields"][pname] = rate_value if rate_value is not None else _window_yield(rate_h, win["lo"], win["hi"])
        env = resolve_envelope(chc, ov) if envelope else None
        if env is not None:
            ename = env.get("name", ENVELOPE_NAME)
            opts = {k: v for k, v in env.items() if k not in ("name", "title")}
            opts["families"] = {fam: tuple(orders) for fam, orders in env["families"].items()}
            try:
                ch.add(ename, mc.Envelope(**opts), title=env.get("title", "Background envelope"))
            except (mc.ModelError, ValueError) as e:
                raise ConfigError(f"channel '{chc['name']}' envelope: {e}") from None
            enames.add(ename)
            info["channels"][chc["name"]]["envelope"] = dict(env, name=ename)

    present = {pname for ch in info["channels"].values() for pname in ch["yields"]} | enames
    for r in cfg.get("rate_params", []):
        if not any(_matches(pn, r["processes"]) for pn in present):
            continue            # every process it names is disabled
        model.rate_param(r["name"], _sel(r["processes"]), channels=_sel(r.get("channels", "*")),
                         init=r.get("init", 1.), range=tuple(r.get("range", (0., 10.))), frozen=r.get("frozen", False))
    if SCALE_PARAMETER not in {r["name"] for r in cfg.get("rate_params", [])}:
        # the exposure scale of the livetime_scan task: every process, frozen at 1 by every task and in the card (a declared
        # rate_param of that name replaces it)
        model.rate_param(SCALE_PARAMETER, "*", init=1., range=(0., 100.), frozen=True)
        info["auto_rate_params"] = [SCALE_PARAMETER]
    sp = cfg.get("scale_params")
    if sp is not None:
        # one scale_<process> per process of the model (sorted), as the assumption scans set them with --setParameters
        for pname in sorted(present):
            if _matches(pname, sp.get("processes", "*")):
                model.rate_param(f"scale_{pname}", pname, init=sp.get("init", 1.), range=tuple(sp.get("range", (0., 100.))),
                                 frozen=sp.get("frozen", True))
    u = cfg.get("uncertainties", {})
    for x in u.get("lnN", []):
        if not any(_matches(pn, x["processes"]) for pn in present):
            continue
        value = ov["lnN"][x["name"]] if x["name"] in ov["lnN"] else x.get("kappa", (x.get("up"), x.get("down")))
        model.lnN(x["name"], value, processes=_sel(x["processes"]), channels=_sel(x.get("channels", "*")), group=x.get("group"))
    for x in u.get("shape_shift", []):
        model.shape_shift(x["name"], shift=x.get("shift", 0.), stretch=x.get("stretch", 0.), about=x.get("about"),
                          processes=_sel(x.get("processes", "*")), channels=_sel(x.get("channels", "*")),
                          axis=x.get("axis"))
    for lname, kappa, pname, chname in tf_lnN:        # transfer-factor uncertainties of CR-derived rates
        model.lnN(lname, kappa, processes=pname, channels=chname)
    for x in u.get("params", []):
        model.param(x["name"], mean=x.get("mean", 0.), sigma=x["sigma"])
    free = [n for n in (_as_list(u["unconstrained"]) if "unconstrained" in u else []) if ov["prior"].get(n) != "constrained"]
    free += [n for n, m in ov["prior"].items() if m == "free" and n not in free]
    if free:
        model.unconstrained(*free)
    ms = ov["mc_stats"] if ov["mc_stats"] is not None else u.get("mc_stats")
    if isinstance(ms, bool):
        model.mc_stats(enabled=ms, auto=False)
    elif isinstance(ms, dict):
        model.mc_stats(**{"enabled": True, "auto": False, **ms})
    if "groups" in cfg:
        known = _nuisance_names(cfg, {c["name"]: c for c in cfg["channels"]})
        for gname, pats in cfg["groups"].items():
            members = [k for k in known if any(fnmatch.fnmatchcase(k, pat) for pat in _as_list(pats))]
            model.group(gname, members)         # names without an effect in the card (e.g. mcstat_* with mc_stats off) are skipped
    model.overview = dict(entries=overview, windows=windows)      # read by write_overview()
    fl = cfg.get("figure_label")
    model.figure_label = tuple(fl + [None] * (2 - len(fl))) if fl else (cfg["name"], poi.get("reference", {}).get("label"))
    if cfg["schema"] == SCHEMA:                    # schema /1 cards keep their text
        model.header = _header(cfg, ov, info, model)
    model.counting = _counting_spec(cfg, ov)       # read by make_counting_model() and build()
    model.counting_inputs = cc_inputs
    model.counting_units = {c_["name"]: _unit(c_["observable"].get("title")) for c_ in cfg["channels"]}
    return model, info


def _counting_spec(cfg, ov):
    """The counting model to write next to the shape model, or None: {dir, windows {channel: spec or None}, drop_rate_params,
    lnN} from the config's `counting` block and the `counting`/`counting_window` overrides."""
    block = cfg.get("counting")
    on = ov["counting"] if ov["counting"] is not None else (block is not None and block.get("enabled", True))
    if not on:
        return None
    block = block or {}
    general = block.get("window")
    windows = {}
    for c_ in cfg["channels"]:
        n = c_["name"]
        spec = general.get(n) if isinstance(general, dict) else general
        spec = ov["counting_window"].get(None, spec)
        windows[n] = ov["counting_window"].get(n, spec)
    return dict(dir=block.get("dir", COUNTING_DIR), windows=windows, drop_rate_params=_as_list(block.get("drop_rate_params", [])),
                lnN=list(block.get("lnN", [])))


def make_counting_model(model, results=None):
    """(cc, windows): the cut-and-count mu2ecombine Model of the shape `model` built by make_model (one bin per channel, in the
    window of the `counting` block or overrides; mu2ecombine.counting_model) and {channel: (lo, hi)}. The model's rate
    parameters named by counting.drop_rate_params are left out and its lnN entries replace those of the same name. The card
    header is the shape model's plus `Window (<channel>): lo - hi <unit>`. `results` = model.build() (default: build it)."""
    import mu2ecombine as mc
    spec = getattr(model, "counting", None)
    if spec is None:
        raise ConfigError("the config has no counting model: add a 'counting' block or pass counting=1")
    cc, windows = mc.counting_model(model, results, windows=spec["windows"], inputs=model.counting_inputs,
                                    name=f"{model.name}_cc")
    drop = set(spec["drop_rate_params"])
    cc.rate_params = [r for r in cc.rate_params if r[0] not in drop]
    cc.frozen = [n for n in cc.frozen if n not in drop]
    replaced = {x["name"] for x in spec["lnN"]}
    cc.nuisances = [n for n in cc.nuisances if not (n.kind == "lnN" and n.name in replaced)]
    for x in spec["lnN"]:
        cc.lnN(x["name"], x.get("kappa", (x.get("up"), x.get("down"))), processes=_sel(x["processes"]),
               channels=_sel(x.get("channels", "*")), group=x.get("group"))
    base, units = model.header, model.counting_units

    def header(res):
        lines = list(base(res) if callable(base) else base) or ["Combine model written by mu2estat.config_builder"]
        return lines + [f"Window ({ch}): {lo:.2f} - {hi:.2f}" + (f" {units[ch]}" if units.get(ch) else "")
                        for ch, (lo, hi) in windows.items()]
    cc.header = header
    return cc, windows


def _sum(hists):
    """The sum of TH1s (the first is added to)."""
    total = hists[0]
    for h in hists[1:]:
        total.Add(h)
    return total


def _unit(title):
    """'MeV/c' from an observable title like 'Momentum (MeV/c)'; '' if it has no trailing parenthesis."""
    m = re.search(r"\(([^()]*)\)\s*$", title or "")
    return m.group(1) if m else ""


def _window_sum(h, lo, hi, what):
    """(sum, error) of the bins of h in [lo, hi] (bin edges of h), error from the bin errors in quadrature."""
    import numpy as np
    from mu2ecombine.hist import arrays
    edges, values, variances = arrays(h)
    ok = []
    for x in (lo, hi):
        i = np.where(np.abs(edges - x) <= 1e-6 * max(1., abs(x)))[0]
        if not len(i):
            raise ConfigError(f"{what}: the window edge {x:g} is not a bin edge of the histogram "
                              f"({edges[0]:g}-{edges[-1]:g}, {len(edges) - 1} bins)")
        ok.append(int(i[0]))
    return float(values[ok[0]:ok[1]].sum()), float(np.sqrt(variances[ok[0]:ok[1]].sum()))


def _rate_source(mc, where, read, rate, fallback, nominal, win, obs):
    """(rate histogram on the channel binning, rate number or None, detail dict or None, [(lnN name, kappa)]) of a process.
    Without `rate`/`rate_fallback`: the process histogram. `rate`: the rate is the window integral of the summed `from`
    histograms times the transfer factor (explicit `scale`, or measured as numerator / denominator integrals of `scale_from`),
    with the MC uncertainty of the control-region histograms (and of the factor, unless it is its own lnN); the per-bin
    distribution is the control region's (the shape source overrides it). `rate_fallback`: a number
    (sum of the histograms' window integral / divide_by), used only if the process histogram has no events in the window."""
    import numpy as np
    from mu2ecombine.model import binning
    edges = np.asarray(binning(obs), dtype=float)
    lo, hi = win["lo"], win["hi"]
    if rate is None and fallback is None:
        return nominal, None, None, []
    if rate is None:
        have = _window_yield(nominal, lo, hi)
        if have > 0.:
            return nominal, None, dict(source="process histogram", fallback_taken=False), []
        total, _ = _window_sum(_rebinned(mc, where, read(fallback["hists"]), edges), lo, hi, where)
        return nominal, total / fallback["divide_by"], dict(
            source="rate_fallback", fallback_taken=True, hists=fallback["hists"], divide_by=fallback["divide_by"],
            rate=total / fallback["divide_by"]), []
    try:
        cr = read(rate["from"])
    except mc.InputError as e:
        raise ConfigError(f"{where}: rate.from: {e}") from None
    wlo, whi = rate.get("window", [lo, hi])
    n, en = _window_sum(cr, wlo, whi, f"{where}: rate.from window")
    if n <= 0.:
        raise ConfigError(f"{where}: the rate histograms {rate['from']} have no events in the window {wlo:g}-{whi:g}")
    detail = dict(source="control region", **{"from": rate["from"]}, window=[wlo, whi], cr_integral=n, cr_error=en)
    rel = en / n
    lnN = []
    if "scale_from" in rate:
        sf = rate["scale_from"]
        slo, shi = sf.get("window", [wlo, whi])
        try:
            num, den = read([sf["numerator"]]), read([sf["denominator"]])
        except mc.InputError as e:
            raise ConfigError(f"{where}: rate.scale_from: {e}") from None
        (a, ea), (b, eb) = (_window_sum(num, slo, shi, f"{where}: rate.scale_from.numerator"),
                            _window_sum(den, slo, shi, f"{where}: rate.scale_from.denominator"))
        if a <= 0. or b <= 0.:
            raise ConfigError(f"{where}: rate.scale_from has no events: numerator {a:.6g}, denominator {b:.6g} in "
                              f"{slo:g}-{shi:g}")
        scale, rel_tf = a / b, float(np.hypot(ea / a, eb / b))
        detail["scale_from"] = dict(numerator=sf["numerator"], denominator=sf["denominator"], window=[slo, shi],
                                    numerator_integral=a, denominator_integral=b, scale=scale, rel_error=rel_tf)
        if "lnN" in sf:
            lnN.append((sf["lnN"], 1. + rel_tf))
            detail["scale_from"]["lnN"] = sf["lnN"]
        else:
            rel = float(np.hypot(rel, rel_tf))        # no separate nuisance: it goes into the process' MC uncertainty
    else:
        scale = float(rate["scale"])
    total = n * scale
    detail.update(scale=scale, rate=total, rel_error=rel)
    # the bin contents follow the control region's shape in the window; the errors are set so that the histogram's
    # relative uncertainty is `rel` (what mu2ecombine reports as the process' MC uncertainty)
    shape = _rebinned(mc, where, cr, edges)
    _, v, _ = mc.hist.arrays(shape)
    if v.sum() <= 0.:
        raise ConfigError(f"{where}: the rate histograms have no events in the channel window {lo:g}-{hi:g} to take the "
                          "per-bin shape from: give shape.hists")
    c = v * (total / v.sum())
    err = c * rel * (c.sum() / np.sqrt((c * c).sum()))
    return mc.hist.make(edges, c, err ** 2, "rate"), None, detail, lnN


def _replace_tail(mc, where, tail, nominal, win, obs, read):
    """(histogram, detail) of a process whose bins above `tail.start` are the generated spectrum (`truth`) convolved with
    the detector `response`, normalized to the process histogram's content above `start` (build_model.py's DIO tail). The
    result has the channel binning. Not applied if the window ends at or below `start` (detail.applied false)."""
    import numpy as np
    from mu2ecombine.model import binning
    edges = np.asarray(binning(obs), dtype=float)
    detail = dict(start=tail["start"], truth=tail["truth"], response=tail["response"], rel_error=tail["rel_error"],
                  applied=bool(win["hi"] > tail["start"]))
    if not detail["applied"]:
        return nominal, detail
    h = _rebinned(mc, where, nominal, edges)
    try:
        reference = mc.convolved(read(tail["truth"]), read(tail["response"]), edges)
        out = mc.replace_tail(h, tail["start"], reference, rel_error=tail["rel_error"])
    except (mc.InputError, mc.hist.HistError, ValueError) as e:
        raise ConfigError(f"{where}: tail: {e}") from None
    # keep the histogram's full range (the overview figure) if it has the channel's binning; else the window only
    e, v, var = mc.hist.arrays(nominal)
    eo, vo, varo = mc.hist.arrays(out)
    i = int(np.searchsorted(e, eo[0] - 1e-9))
    if i + len(vo) <= len(v) and np.allclose(e[i:i + len(vo) + 1], eo, rtol=0, atol=1e-9):
        v, var = v.copy(), var.copy()
        v[i:i + len(vo)], var[i:i + len(vo)] = vo, varo
        out = mc.hist.make(e, v, var, nominal.GetName())
    return out, detail


def _rebinned(mc, where, h, edges):
    try:
        return mc.rebin_to(h, edges)
    except Exception as e:
        raise ConfigError(f"{where}: cannot rebin to the window {edges[0]:g}-{edges[-1]:g} (bin width "
                          f"{edges[1] - edges[0]:g}): {e}") from None


def _combine(mc, where, res, raw, target):
    """The shape source: the histograms of `shape.hists` rebinned (and cut) to `target`, each normalized to unit area
    (combine 'unit') or multiplied by its weight (combine 'weights'), then summed. Combining assumes the histograms have the
    same shape."""
    combine = res.get("combine", "sum")
    parts = []
    for i, (path, h) in enumerate(zip(res["hists"], raw)):
        r = _rebinned(mc, f"{where}: shape histogram {path}", h, target)
        if combine == "unit":
            a = mc.hist.integral(r)
            if a <= 0.:
                raise ConfigError(f"{where}: shape histogram {path} is empty in {target[0]:g}-{target[-1]:g}: it cannot be "
                                  "normalized to unit area")
            r.Scale(1. / a)
        elif combine == "weights":
            r.Scale(res["weights"][i])
        parts.append(r)
    return _sum(parts)


def _empty_reason(mc, res, nominal, raw_shape, rate_h, rate_value, win, obs):
    """(reason, no_extension) of a process. `reason` (a string, or None) says why it is empty after the cuts: no positive
    yield in the channel window, or (a fitted shape) no MC entries in the histogram its fit is made to, over the fit range.
    `no_extension` is True if the process has entries but the shape source has none in the part of the fit range beyond
    the window (e.g. a window-cut histogram and a fit range reaching below the window)."""
    import numpy as np
    from mu2ecombine.model import binning
    edges = np.asarray(binning(obs), dtype=float)
    value = rate_value if rate_value is not None else _window_yield(rate_h, win["lo"], win["hi"])
    if not value > 0.:
        return f"zero or negative yield ({value:.6g}) in the channel window {win['lo']:g}-{win['hi']:g}", False
    kind = res["model"]
    if kind in ("template", "uniform") or rate_value is not None or res.get("function") == "uniform":
        return None, False
    sf = res.get("sparse_fallback")
    if sf is not None and sf["model"] == "uniform":
        return None, False              # an empty source takes the uniform fallback
    fit_range = tuple(res["fit_range"]) if "fit_range" in res else None
    try:
        wide = mc.Fit("uniform", nominal, fit_range=fit_range).fit_edges(edges)
        source = _combine(mc, "", res, raw_shape, wide) if raw_shape else nominal
        total = mc.hist.integral(mc.rebin_to(source, wide))
        inside = mc.hist.integral(mc.rebin_to(source, edges))
    except ConfigError as e:
        return ("the shape histograms are empty in the fit range" if "is empty in" in str(e) else None), False
    except Exception:
        return None, False              # not an emptiness problem: the build reports it
    if not total > 0.:
        lo, hi = (fit_range if fit_range is not None else (edges[0], edges[-1]))
        return f"no MC entries in the fit range {lo:g}-{hi:g}", False
    return None, len(wide) != len(edges) and not total - inside > 0.


def _make_shape(mc, where, res, nominal, raw_shape, variations, win, obs, obs_title, rate_value=None):
    """(shape for Channel.add, treatment dict) of one process from its resolved shape (resolve_shape): the rate histogram
    (or `rate_value`, a number), the shape-source histograms (`shape.hists`, read but not yet combined) and the variations
    {name: (up, down, mode)}."""
    import numpy as np
    from mu2ecombine.model import binning
    edges = np.asarray(binning(obs), dtype=float)
    kind = res["model"]
    treat = dict(model=kind, variations=sorted(variations), unit=_unit(obs_title))
    if res.get("hists"):
        treat["shape_hists"] = list(res["hists"])
        if len(res["hists"]) > 1:
            treat["combine"] = res.get("combine")
            if "weights" in res:
                treat["weights"] = res["weights"]
    fit_range = tuple(res["fit_range"]) if "fit_range" in res else None
    try:
        wide = mc.Fit("uniform", nominal, fit_range=fit_range).fit_edges(edges) if kind != "template" else edges
    except (mc.shapes.ShapeError, ValueError) as e:
        raise ConfigError(f"{where}: {e}") from None
    shape_h = _combine(mc, where, res, raw_shape, wide) if raw_shape else None
    if kind == "template" and rate_value is not None:
        kind, res = "uniform", {k: v for k, v in res.items() if k not in ("function", "order", "params")}   # as build_model.py
        treat["model"] = kind
    if kind == "template":
        if variations or shape_h is not None:
            return mc.Template(nominal, shape=shape_h, variations=variations or None), treat
        return nominal, treat
    function = "uniform" if kind == "uniform" else res["function"]
    sf = res.get("sparse_fallback")
    if sf is not None:
        _, values, _ = mc.hist.arrays(mc.rebin_to(nominal, edges))
        frac = float(np.count_nonzero(values > 0.)) / len(values)
        treat["sparse"] = dict(filled_fraction=frac, min_filled_fraction=sf["min_filled_fraction"], fallback_taken=False)
        if frac < sf["min_filled_fraction"]:
            treat["sparse"]["fallback_taken"] = True
            function, kind = sf["model"], sf["model"]
            res = {k: v for k, v in res.items() if k not in ("order", "params")}
    treat.update(model=kind, function=function, binned=bool(res.get("binned", True)))
    kwargs = {}
    if function != "uniform":
        if "order" in res:
            kwargs["order"] = treat["order"] = res["order"]
        if "params" in res:
            kwargs["params"] = {k: (tuple(v) if isinstance(v, list) else v) for k, v in res["params"].items()}
            treat["params"] = res["params"]
    if fit_range is not None:
        treat["fit_range"] = list(fit_range)
    source = shape_h if shape_h is not None else nominal
    rate = rate_value if rate_value is not None else nominal
    try:
        fit = mc.Fit(function, source, rate=rate, fit_range=fit_range, binned=treat["binned"], **kwargs)
    except (mc.shapes.ShapeError, ValueError) as e:
        raise ConfigError(f"{where}: {e}") from None
    if len(wide) != len(edges):
        # the shape source must populate the fit range beyond the window: an error, never a silent fallback to the window
        def outside(h):
            return mc.hist.integral(mc.rebin_to(h, wide)) - mc.hist.integral(mc.rebin_to(h, edges))
        if outside(source) <= 0.:
            raise ConfigError(f"{where}: the shape histograms {res.get('hists') or ['of the process']} have no entries in the "
                              f"fit range {fit_range[0]:g}-{fit_range[1]:g} beyond the window {edges[0]:g}-{edges[-1]:g}: take "
                              "the shape from histograms without the window's cut (shape.hists), or fit in the window")
        for vname, (up, down, _) in variations.items():
            try:
                empty = outside(up) <= 0. or outside(down) <= 0.
            except Exception as e:
                raise ConfigError(f"{where}: the variation '{vname}' does not cover the fit range: {e}") from None
            if empty:
                raise ConfigError(f"{where}: the variation '{vname}' has no entries in the fit range beyond the window: "
                                  "use sets whose histograms cover it, or switch the nuisance off (prior.<name>=off)")
    if variations:
        fit.variations = mc.shapes.as_variations({n: (mc.rebin_to(u, wide), mc.rebin_to(d, wide), m)
                                                  for n, (u, d, m) in variations.items()})
    return fit, treat


def _sel(v):
    return v if isinstance(v, str) else list(v)


def _matches(name, patterns):
    from mu2ecombine.model import matches
    return matches(name, patterns)


def _sample(cfg, sample):
    for s in cfg["samples"]:
        if s["name"] == sample:
            return s
    return {}


def _title(cfg, sample):
    return _sample(cfg, sample).get("title")


def _header(cfg, ov, info, model):
    """The card header (a function of the built results, for Model.header): the automatic lines `R_mue used for signal`
    (from poi.reference), the config's card_comments, and `Signal efficiency (<channel>)`: the signal's card rate over the
    number of signal events at the reference, npot x rate x the sample's scale factors (only for signals normalized by
    'ngen' without a spectrum_width). Nothing is written if none of them applies. The format is the one the analysis
    studies read (`# R_mue used for signal: 1.000e-15`)."""
    ref = cfg.get("poi", {}).get("reference")
    static = ([f"R_mue used for signal: {ref['value']:.3e}"] if ref else []) + list(cfg.get("card_comments", []))
    for r in sorted(info.get("shape_ranges", []), key=lambda r: (r["channel"], r["process"])):
        static.append(f"Shape fit range ({r['channel']}/{r['process']}): {r['range'][0]:g} - {r['range'][1]:g}"
                      + (f" {r['unit']}" if r["unit"] else "") + (f" ({r['note']})" if r.get("note") else ""))
    n_signal = {}
    for s in cfg["samples"]:
        n, name = s["normalization"], s["name"]
        if s.get("signal", False) and info["enabled"].get(name) and n["method"] == "ngen" and "spectrum_width" not in n \
                and name in info["samples"]:
            npot = ov["npot"].get(name, n["npot"]) * ov["npot_scale"]
            n_signal[name] = npot * ov["rate"].get(name, n["rate"]) * info["samples"][name]["normalization"]["factor"]
    signals = {ch["name"]: [(p.get("name", p["sample"]), p["sample"]) for p in ch["processes"] if p["sample"] in n_signal]
               for ch in cfg["channels"]}

    def header(results):
        lines = list(static)
        for ch, procs in signals.items():
            for pname, sname in procs:
                if ch in results and pname in results[ch].card_rates:
                    label = ch if len(procs) == 1 else f"{ch}/{pname}"
                    lines.append(f"Signal efficiency ({label}): {results[ch].card_rates[pname] / n_signal[sname]:.3e}")
        return (["Combine model written by mu2estat.config_builder"] + lines) if lines else []
    return header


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


def _record_fits(outdir, info):
    """Add the written model's per-process kind and fit status (function, fit_status, chi2, ndf, params, at_limit, fit_range)
    to the treatment of each process in info (-> config_builder.json)."""
    try:
        with open(os.path.join(outdir, "model.json")) as f:
            written = json.load(f)["channels"]
    except (OSError, ValueError, KeyError):
        return
    for ch, d in info["channels"].items():
        if "envelope" in d:
            w = written.get(ch, {})
            e = w.get("processes", {}).get(d["envelope"]["name"], {}).get("envelope")
            if e:
                d["envelope"]["written"] = dict(
                    absorbed=w.get("absorbed"), rate=e["rate"], best=e["best"], data=w.get("data"),
                    accepted=[{k: f[k] for k in ("family", "order", "chi2", "ndof", "p_chi2", "p_ftest")} for f in e["functions"]],
                    tested=len(e["tested"]))
        for p, treat in d.get("treatment", {}).items():
            w = written.get(ch, {}).get("processes", {}).get(p)
            if w:
                treat["written_kind"] = w.get("kind")
                if "fit" in w:
                    treat["fit"] = w["fit"]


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
    if model.counting is not None:       # build once: the counting model is derived from the same fits
        results = model.build()
        model.build = lambda: results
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
    _record_fits(outdir, info)
    if model.counting is not None:
        cc, windows = make_counting_model(model, results)
        cc_dir = os.path.join(outdir, model.counting["dir"])
        summary = cc.write(cc_dir, plots=False, shapes=False)
        info["counting"] = dict(dir=cc_dir, windows={ch: list(w) for ch, w in windows.items()},
                                channels={ch: {p: pr["rate"] for p, pr in c_["processes"].items()}
                                          for ch, c_ in summary["channels"].items()})
    dropped = list(info.get("empty_processes", [])) + _dropped_processes(outdir, info)
    for d in info.get("narrowed_fit_ranges", []):
        print(f"WARNING: channel {d['channel']}: process {d['process']}: {d['reason']}", file=sys.stderr)
    if dropped:
        info["dropped_processes"] = dropped
        for d in dropped:
            print(f"WARNING: channel {d['channel']}: process {d['process']} dropped from the model: {d['reason']}", file=sys.stderr)
    info["figures"] = figures
    if warnings:
        info["figure_warnings"] = warnings
        for w in warnings:
            print(f"WARNING: {w}", file=sys.stderr)
    with open(os.path.join(outdir, "config_builder.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)
    return outdir


def fit_process(config, channel, process, outdir=None, reference=None, **overrides):
    """Build one process of one channel of a config alone (its shape fit and variation refits, or its template or envelope)
    with the flat overrides, to develop or debug a shape choice: reads the histograms, builds no model and writes no card.
    Returns {channel, process, kind, rate, mc_rel_error, treatment, fit | components | envelope, figures, overrides}: `treatment`
    is what the builder did with the process (config_builder.json's entry), `fit` the fit status of mu2ecombine (function,
    fit_status, chi2, ndf, params, at_limit, fit_range). The figures (the fit, linear and log; a template; an envelope) go to
    `outdir`/figures if outdir is given. `reference`: a model directory built from the same config; the result then holds
    `reference` = {fit/chi2 agreement with its model.json, parameters compared, max relative differences}."""
    model, info = make_model(config, **overrides)
    if channel not in model.channels:
        raise ConfigError(f"no channel {channel!r} (channels: {', '.join(model.channels)})")
    if process not in model.channels[channel].processes:
        raise ConfigError(f"channel {channel!r} has no process {process!r} (processes: {', '.join(model.channels[channel].processes)})")
    figdir = os.path.join(outdir, "figures") if outdir else None
    r = model.fit_process(channel, process, figdir=figdir)
    out = dict(channel=channel, process=process, kind=_kind(model, channel, process, r), rate=r.card_rates.get(process),
               mc_rel_error=r.mc_rel.get(process), treatment=info["channels"][channel].get("treatment", {}).get(process),
               overrides=info["overrides"])
    if process in r.fits:
        out["fit"] = r.fits[process].info
    if process in r.components:
        out["components"] = {axis: fit.info for axis, fit in r.components[process].items()}
    if process in r.envelope_info:
        e = r.envelope_info[process]
        out["envelope"] = {k: v for k, v in e.items() if k != "tested"}
    if figdir and os.path.isdir(figdir):
        out["figures"] = sorted(os.path.join(figdir, f) for f in os.listdir(figdir)
                                if f.startswith(f"{channel}_{process}_") and f.endswith(".png"))
    if reference:
        out["reference"] = _compare_reference(reference, channel, process, out)
    return out


def _kind(model, channel, process, r):
    from mu2ecombine import Envelope, Fit, Product
    shape = model.channels[channel].processes[process].shape
    if isinstance(shape, Fit):
        return "fit-binned" if shape.binned else "fit"
    return "envelope" if isinstance(shape, Envelope) else "product" if isinstance(shape, Product) else "template"


def _compare_reference(reference, channel, process, out):
    """Agreement of a fit_process result with the model.json of a model built from the same config."""
    try:
        with open(os.path.join(reference, "model.json")) as f:
            w = json.load(f)["channels"][channel]["processes"][process]
    except (OSError, ValueError, KeyError) as e:
        return dict(compared=False, reason=f"no {channel}/{process} in {reference}/model.json ({type(e).__name__})")
    rep = dict(compared=True, rate=[out["rate"], w.get("rate")])
    if out["rate"] and w.get("rate"):
        rep["rate_rel_diff"] = abs(out["rate"] - w["rate"]) / max(abs(out["rate"]), abs(w["rate"]))
    fa, fb = out.get("fit"), w.get("fit")
    if fa and fb:
        pa, pb = fa.get("params") or {}, fb.get("params") or {}
        rels = {k: abs(pa[k] - pb[k]) / max(abs(pa[k]), abs(pb[k]), 1e-12) for k in pa if k in pb
                and isinstance(pa[k], (int, float)) and isinstance(pb[k], (int, float))}
        rep.update(same_function=fa.get("function") == fb.get("function"), same_status=fa.get("fit_status") == fb.get("fit_status"),
                   same_range=fa.get("fit_range") == fb.get("fit_range"), params_compared=len(rels),
                   max_param_rel_diff=max(rels.values(), default=0.),
                   chi2=[fa.get("chi2"), fb.get("chi2")],
                   chi2_rel_diff=(abs(fa["chi2"] - fb["chi2"]) / max(abs(fa["chi2"]), abs(fb["chi2"]), 1e-12)
                                  if fa.get("chi2") is not None and fb.get("chi2") is not None else None))
    elif bool(fa) != bool(fb):
        rep["fit"] = f"only in {'this fit' if fa else 'the reference model'}"
    return rep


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
