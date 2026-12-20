"""Model builders: Python files that define `build(outdir, **params) -> model directory`.

A builder is where an analysis writes its model once (histogram inputs, processes, uncertainties, with mu2ecombine); tools and
workflows then vary its scalar parameters. `build` returns the directory holding `combined.txt` (as written by
`mu2ecombine.Model.write`). Parameter values from the command line are strings: they are coerced to the type of the
builder's defaults (a module-level `DEFAULTS` dict or the defaults of `build`'s signature), else to int, float or bool,
else kept as text.
"""

import importlib
import importlib.util
import inspect
import os
import sys


class BuilderError(RuntimeError):
    pass


def load_builder(source):
    """Import a builder from a .py file path or a dotted module name; returns the module (checks it has `build`)."""
    try:
        if source.endswith(".py") or os.path.sep in source:
            path = os.path.abspath(source)
            if not os.path.isfile(path):
                raise BuilderError(f"builder file {path} does not exist")
            name = "mu2estat_builder_" + os.path.splitext(os.path.basename(path))[0]
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            sys.path.insert(0, os.path.dirname(path))   # a builder may import sibling modules
            try:
                spec.loader.exec_module(module)
            finally:
                sys.path.pop(0)
        else:
            module = importlib.import_module(source)
    except BuilderError:
        raise
    except Exception as e:
        raise BuilderError(f"cannot import builder {source}: {type(e).__name__}: {e}") from e
    if not callable(getattr(module, "build", None)):
        raise BuilderError(f"builder {source} defines no build(outdir, **params) function")
    return module


def builder_defaults(module):
    """Default parameter values: module.DEFAULTS, else the keyword defaults of build()."""
    if isinstance(getattr(module, "DEFAULTS", None), dict):
        return dict(module.DEFAULTS)
    sig = inspect.signature(module.build)
    return {n: p.default for n, p in sig.parameters.items()
            if p.default is not inspect.Parameter.empty and p.kind == p.POSITIONAL_OR_KEYWORD and n != "outdir"}


def coerce_value(text, like=None):
    """Convert a string to the type of `like` (bool, int, float, str), or guess if `like` is None."""
    if not isinstance(text, str):
        return text
    s = text.strip()
    if isinstance(like, bool):
        if s.lower() in ("1", "true", "yes", "on"):
            return True
        if s.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"cannot read {text!r} as a boolean")
    if isinstance(like, int):
        return int(float(s))
    if isinstance(like, float):
        return float(s)
    if isinstance(like, str):
        return s
    for conv in (int, float):
        try:
            return conv(s)
        except ValueError:
            pass
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    return s


def parse_params(items):
    """['k=v', ...] (or a dict) -> {k: 'v'} (raw strings)."""
    if isinstance(items, dict):
        return dict(items)
    out = {}
    for item in items or ():
        if "=" not in item:
            raise BuilderError(f"parameter {item!r} is not of the form name=value")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def coerce_params(module, params):
    defaults = builder_defaults(module)
    out = {}
    for k, v in params.items():
        try:
            out[k] = coerce_value(v, defaults.get(k))
        except ValueError as e:
            raise BuilderError(f"parameter {k}: {e}") from e
    return out


def build_model(source, outdir, params=None):
    """Load the builder, coerce `params`, call build(outdir, **params); returns the model directory (absolute).

    Raises BuilderError (the CLI turns it into an error result)."""
    module = load_builder(source)
    kwargs = coerce_params(module, parse_params(params))
    outdir = os.path.abspath(outdir)
    try:
        model_dir = module.build(outdir, **kwargs)
    except BuilderError:
        raise
    except Exception as e:
        raise BuilderError(f"build() failed: {type(e).__name__}: {e}") from e
    model_dir = os.path.abspath(model_dir or outdir)
    if not os.path.isfile(os.path.join(model_dir, "combined.txt")):
        raise BuilderError(f"build() returned {model_dir}, which has no combined.txt")
    return model_dir
