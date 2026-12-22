"""Command line: python -m mu2estat {list,describe,env,build,run,describe-config,validate-config,fit-process,compare-models,serve}.

Every command that does work can write the result contract as JSON (--json); the exit status is 0 for status 'success'
and 1 otherwise, so a workflow can use either. The MCP server (mcp_server.py, `serve`) wraps the same commands.
"""

import argparse
import json
import os
import sys

from . import __version__, builders, env, runner
from .studies._common import result
from .tasks import TASKS, ParamError, merge_combine_args, run_task


def _emit(res, path=None, quiet=False):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        runner.write_json(path, res)
    if not quiet:
        print(res["message"] if res["message"] else res["status"])
        for k, v in res["metadata"].items():
            if isinstance(v, (int, float, str)) and not isinstance(v, bool) and k not in ("task",):
                print(f"  {k}: {v}")
    return 0 if res["status"] == "success" else 1


def cmd_list(args):
    if args.json:
        print(json.dumps([t.to_dict() for t in TASKS.values()], indent=1))
    else:
        for t in TASKS.values():
            print(f"{t.name:22s} {t.description}")
    return 0


def cmd_describe(args):
    if args.task not in TASKS:
        print(f"unknown task '{args.task}'; available: {sorted(TASKS)}", file=sys.stderr)
        return 2
    t = TASKS[args.task]
    if args.json:
        print(json.dumps(t.to_dict(), indent=1))
        return 0
    print(f"{t.name}: {t.description}\nmetrics: {', '.join(t.metrics)}\nparameters (--param name=value):")
    print("  model      model directory, datacard or workspace (--model)")
    for p in t.params:
        extra = f" [{p.minimum}, {p.maximum}]" if p.minimum is not None or p.maximum is not None else ""
        extra += f" choices {list(p.choices)}" if p.choices else ""
        print(f"  {p.name:15s} {p.kind:6s} default {p.default!r}{extra}: {p.description}")
    return 0


def cmd_env(args):
    rep = env.environment_report()
    if args.json:
        print(json.dumps(runner.json_safe(rep), indent=1))
    else:
        for k, v in rep.items():
            print(f"{k}: {v}")
    return 0 if rep["ok"] else 1


def do_build(builder, params, out):
    """Build a model; returns the result contract with the model directory in metadata."""
    try:
        model_dir = builders.build_model(builder, out, params)
    except (builders.BuilderError, ValueError) as e:
        return result("error", str(e))
    meta = {"model_dir": model_dir, "card": os.path.join(model_dir, "combined.txt")}
    mj = os.path.join(model_dir, "model.json")
    if os.path.isfile(mj):
        with open(mj) as f:
            summary = json.load(f)
        meta.update(pois={k: list(v) for k, v in summary.get("pois", {}).items()}, channels=list(summary.get("channels", {})))
    cbj = os.path.join(model_dir, "config_builder.json")
    if os.path.isfile(cbj):          # warnings recorded by the config builder
        with open(cbj) as f:
            cbi = json.load(f)
        for k in ("dropped_processes", "narrowed_fit_ranges", "figure_warnings"):
            if cbi.get(k):
                meta[k] = cbi[k]
    figures = model_figures(model_dir)
    if figures:
        meta["figures"] = figures
    return result("success", f"model written to {model_dir}" + (f" ({len(figures)} figures in {os.path.join(model_dir, 'figures')})" if figures else ""),
                  files=[meta["card"]] + ([mj] if os.path.isfile(mj) else []) + figures, **meta)


def model_figures(model_dir):
    """Paths of the model figures (<model_dir>/figures/*.png) written by the builder, sorted; [] if none."""
    figdir = os.path.join(model_dir, "figures")
    return sorted(os.path.join(figdir, f) for f in os.listdir(figdir) if f.endswith(".png")) if os.path.isdir(figdir) else []


def cmd_build(args):
    res = do_build(args.builder, args.param, args.out)
    return _emit(res, args.json)


def cmd_run(args):
    params = {}
    try:
        for item in args.param or ():
            if "=" not in item:
                raise ParamError(f"parameter {item!r} is not of the form name=value")
            k, v = item.split("=", 1)
            params[k.strip()] = v.strip()
    except ParamError as e:
        return _emit(result("error", str(e)), args.json)
    if args.combine_args:
        try:
            params["extra_args"] = merge_combine_args(params.get("extra_args", ""), *args.combine_args)
        except ValueError as e:
            return _emit(result("error", f"--combine-args: {e}"), args.json)
    workdir = args.out or os.path.join(os.getcwd(), f"mu2estat_{args.task}")
    model = args.model
    if args.builder:
        b = do_build(args.builder, args.build_param, os.path.join(workdir, "model"))
        if b["status"] != "success":
            return _emit(b, args.json)
        model = b["metadata"]["model_dir"]
    if not model:
        return _emit(result("error", "give --model or --builder"), args.json)
    res = run_task(args.task, model, workdir, params)
    if args.builder and res.get("status") == "success":
        for k in ("dropped_processes", "narrowed_fit_ranges", "figure_warnings"):
            if b["metadata"].get(k):
                res["metadata"][k] = b["metadata"][k]
        figures = b["metadata"].get("figures", [])
        if figures:      # the figures of the model that was built for this run
            res["metadata"]["model_figures"] = figures
            res["files"] = list(res.get("files", [])) + [f for f in figures if f not in res.get("files", [])]
    return _emit(res, args.json)


def _write_or_print(obj, path):
    text = json.dumps(obj, indent=1, default=str)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            f.write(text + "\n")
    else:
        print(text)


def cmd_describe_config(args):
    """Knobs and structure of a config-builder JSON file (no ROOT needed); exit 1 if the config has problems."""
    from . import config_builder
    d = config_builder.describe_config(args.config)
    _write_or_print(d, args.json)
    for p in d["problems"]:
        print(f"PROBLEM: {p}", file=sys.stderr)
    return 1 if d["problems"] else 0


def cmd_validate_config(args):
    """Validate a config-builder JSON file and key=value overrides against it (no ROOT needed); exit 1 on problems."""
    from . import config_builder
    ov = {}
    for item in args.overrides:
        if "=" not in item:
            print(f"override {item!r} is not of the form key=value", file=sys.stderr)
            return 2
        k, v = item.split("=", 1)
        ov[k.strip()] = v.strip()
    rep = config_builder.validate_report(args.config, ov)
    if args.json:
        _write_or_print(rep, args.json)
    elif rep["ok"]:
        print(f"OK: {args.config} with {len(ov)} override(s)")
    for p in rep["problems"]:
        print(f"PROBLEM: {p}", file=sys.stderr)
    return 0 if rep["ok"] else 1


def _overrides(items):
    out = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"override {item!r} is not of the form key=value")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def do_fit_process(config, channel, process, out, overrides=None, reference=None):
    """fit_process of the config builder as a result contract: the fit status, the figures (files) and the treatment."""
    from . import config_builder
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    try:
        rep = config_builder.fit_process(os.path.abspath(config), channel, process, outdir=out, reference=reference,
                                         **(overrides or {}))
    except config_builder.ConfigError as e:
        return result("error", str(e))
    fit = rep.get("fit") or {}
    msg = f"{channel}/{process}: {rep['kind']}, rate {rep['rate']:.6g}" if rep.get("rate") is not None else f"{channel}/{process}"
    if fit:
        msg += f"; {fit.get('function')} fit {fit.get('fit_status')}, chi2/ndf {fit.get('chi2')}/{fit.get('ndf')}"
    flat = {k: v for k, v in (("function", fit.get("function")), ("fit_status", fit.get("fit_status")), ("chi2", fit.get("chi2")),
                              ("ndf", fit.get("ndf")), ("at_limit", fit.get("at_limit"))) if v is not None}
    path = os.path.join(out, "fit_process.json")
    runner.write_json(path, result("success", msg, files=rep.get("figures", []), **rep, **flat))
    return result("success", msg, files=[path] + rep.get("figures", []), **rep, **flat)


def cmd_fit_process(args):
    try:
        ov = _overrides(args.param)
    except ValueError as e:
        return _emit(result("error", str(e)), args.json)
    return _emit(do_fit_process(args.config, args.channel, args.process, args.out, ov, args.reference), args.json)


def cmd_compare_models(args):
    params = {"other": args.b, "rel_tol": args.rel_tol, "abs_tol": args.abs_tol, "max_listed": args.max_listed}
    res = run_task("compare_models", args.a, args.out or os.path.join(os.getcwd(), "mu2estat_compare_models"), params)
    return _emit(res, args.json, quiet=args.quiet)       # 0 once the comparison ran; `identical` is in the metadata


def cmd_serve(args):
    from .mcp_server import main as serve
    return serve(["--transport", args.transport, "--host", args.host, "--port", str(args.port)])


def make_parser():
    p = argparse.ArgumentParser(prog="python -m mu2estat", description="Mu2eStat: Combine studies for Mu2e analyses")
    p.add_argument("--version", action="version", version=f"mu2estat {__version__}")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("list", help="list the tasks")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_list)
    s = sub.add_parser("describe", help="describe one task: parameters, defaults, metrics")
    s.add_argument("task")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_describe)
    s = sub.add_parser("env", help="report the Combine/ROOT environment")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_env)
    s = sub.add_parser("build", help="build a model with a builder file")
    s.add_argument("--builder", required=True, help="builder .py file or module defining build(outdir, **params)")
    s.add_argument("--param", action="append", help="builder parameter name=value (repeatable)")
    s.add_argument("--out", required=True, help="output directory")
    s.add_argument("--json", help="write the result contract to this file")
    s.set_defaults(func=cmd_build)
    s = sub.add_parser("run", help="run a task on a model")
    s.add_argument("task", help=f"one of: {', '.join(TASKS)}")
    s.add_argument("--model", help="model directory, datacard or workspace")
    s.add_argument("--builder", help="build the model first with this builder (into <out>/model)")
    s.add_argument("--build-param", action="append", help="builder parameter name=value (with --builder)")
    s.add_argument("--param", action="append", help="task parameter name=value (repeatable; see `describe`)")
    s.add_argument("--combine-args", action="append", metavar="'ARGS'",
                   help="extra Combine arguments as one quoted string, e.g. --combine-args '--noFitAsimov --rAbsAcc 0.001' "
                        "(repeatable; a given option replaces the task's own occurrence of it)")
    s.add_argument("--out", help="work directory (default: ./mu2estat_<task>)")
    s.add_argument("--json", help="write the result contract to this file")
    s.set_defaults(func=cmd_run)
    s = sub.add_parser("describe-config", help="list the samples, channels and override knobs of a config_builder JSON file")
    s.add_argument("config", help="config JSON file (schema mu2estat.config_builder/1)")
    s.add_argument("--json", metavar="PATH", help="write the JSON here instead of printing it")
    s.set_defaults(func=cmd_describe_config)
    s = sub.add_parser("validate-config", help="validate a config_builder JSON file and overrides (exit 1 on problems)")
    s.add_argument("config")
    s.add_argument("overrides", nargs="*", help="key=value overrides to check, e.g. scale.cosmics=1.2")
    s.add_argument("--json", metavar="PATH", help="write {ok, problems, message} here instead of printing")
    s.set_defaults(func=cmd_validate_config)
    s = sub.add_parser("fit-process", help="build one process of one channel of a config alone (shape fit + figures), to debug a shape choice")
    s.add_argument("config", help="config_builder JSON file (schema /2)")
    s.add_argument("channel")
    s.add_argument("process")
    s.add_argument("--param", action="append", metavar="KEY=VALUE",
                   help="config override (repeatable), e.g. function.cosmic=chebychev order.cosmic=3 hist_dir=...")
    s.add_argument("--reference", metavar="MODEL_DIR", help="a model built from the same config: compare the fit with its model.json")
    s.add_argument("--out", required=True, help="output directory (figures/ and fit_process.json)")
    s.add_argument("--json", help="write the result contract to this file")
    s.set_defaults(func=cmd_fit_process)
    s = sub.add_parser("compare-models", help="compare two written models: cards, rates, fits, shapes bin by bin, workspace parameters")
    s.add_argument("a", help="model directory A")
    s.add_argument("b", help="model directory B")
    s.add_argument("--rel-tol", type=float, default=1e-6, help="relative tolerance (default 1e-6)")
    s.add_argument("--abs-tol", type=float, default=1e-12, help="absolute tolerance (default 1e-12)")
    s.add_argument("--max-listed", type=int, default=8, help="differences listed per section in compare.json")
    s.add_argument("--out", help="work directory for compare.json (default: ./mu2estat_compare_models)")
    s.add_argument("--json", help="write the result contract to this file")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_compare_models)
    s = sub.add_parser("serve", help="start the MCP server (stdio by default; needs fastmcp)")
    s.add_argument("--transport", choices=("stdio", "http", "streamable-http"), default="stdio")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)
    return p


def main(argv=None):
    args = make_parser().parse_args(argv)
    return args.func(args)
