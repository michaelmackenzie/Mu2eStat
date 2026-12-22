"""Task registry: the single source for the CLI and the (future) MCP server.

Each TaskSpec names a study function, its parameters (type, default, bounds), and the metrics it puts in `metadata`.
The pattern mirrors analysis-mcp's AnalysisSpec/ParamSpec. `run_task` validates and coerces parameters, calls the study
and always returns the result contract `{status, files, message, metadata}` (it never raises).
"""

import inspect
import os
import shlex
from dataclasses import dataclass, field
from typing import Any, Callable

from . import studies
from .studies._common import result

KINDS = ("number", "int", "text", "bool")


COMBINE_ARGS_ALIAS = "combine_args"


class ParamError(ValueError):
    pass


def merge_combine_args(*parts):
    """One shell-quoted string from strings and/or lists of extra Combine arguments (in the order given)."""
    toks = []
    for part in parts:
        if isinstance(part, (list, tuple)):
            toks += [str(t) for t in part]
        elif part:
            toks += shlex.split(str(part))
    return shlex.join(toks)


@dataclass(frozen=True)
class ParamSpec:
    name: str
    description: str
    kind: str = "number"            # number | int | text | bool
    default: Any = None             # None: not set (the study's own default applies)
    minimum: float = None
    maximum: float = None
    choices: tuple = ()

    def coerce(self, value):
        """Convert (a string from the CLI/JSON) to the parameter type and check bounds/choices."""
        try:
            if self.kind == "bool":
                if isinstance(value, str):
                    v = value.strip().lower()
                    if v not in ("1", "true", "yes", "on", "0", "false", "no", "off"):
                        raise ValueError(f"cannot read {value!r} as a boolean")
                    value = v in ("1", "true", "yes", "on")
                value = bool(value)
            elif self.kind == "int":
                value = int(float(value))
            elif self.kind == "number":
                value = float(value)
            else:
                value = str(value)
        except (TypeError, ValueError) as e:
            raise ParamError(f"parameter {self.name}: {e}") from e
        if self.kind in ("number", "int"):
            if self.minimum is not None and value < self.minimum:
                raise ParamError(f"parameter {self.name} = {value} is below the minimum {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                raise ParamError(f"parameter {self.name} = {value} is above the maximum {self.maximum}")
        if self.choices and value not in self.choices:
            raise ParamError(f"parameter {self.name} = {value!r}: choose one of {list(self.choices)}")
        return value

    def schema(self):
        t = {"number": "number", "int": "integer", "text": "string", "bool": "boolean"}[self.kind]
        s = {"type": t, "description": self.description}
        for k, v in (("default", self.default), ("minimum", self.minimum), ("maximum", self.maximum)):
            if v is not None:
                s[k] = v
        if self.choices:
            s["enum"] = list(self.choices)
        return s


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    func: Callable
    params: tuple = ()
    metrics: tuple = ()             # metadata keys (flat) the task produces
    needs_model: bool = True
    uses_combine: bool = True       # False: no Combine call, so no extra_args/combine_args (compare_models)

    def param(self, name):
        return next((p for p in self.params if p.name == name), None)

    def prepare(self, raw):
        """Validate and coerce raw parameters (dict of str/values) -> kwargs for the study function."""
        out = {}
        for k, v in (raw or {}).items():
            if k == COMBINE_ARGS_ALIAS and self.param("extra_args") is not None:
                continue
            p = self.param(k)
            if p is None:
                raise ParamError(f"unknown parameter '{k}' for task {self.name}; available: {[q.name for q in self.params]}")
            out[k] = p.coerce(v)
        if COMBINE_ARGS_ALIAS in (raw or {}):
            try:
                extra = merge_combine_args(out.get("extra_args", ""), raw[COMBINE_ARGS_ALIAS])
            except ValueError as e:
                raise ParamError(f"parameter {COMBINE_ARGS_ALIAS}: {e}") from e
            out["extra_args"] = self.param("extra_args").coerce(extra)
        return out

    def to_dict(self):
        return {"name": self.name, "description": self.description, "metrics": list(self.metrics),
                "parameters": [{"name": "model", "kind": "text", "description": "model directory (with combined.txt), a datacard, or a workspace .root", "required": True},
                               {"name": "workdir", "kind": "text", "description": "directory for outputs (default: ./mu2estat_<task>)", "default": None}]
                + [{"name": p.name, "kind": p.kind, "description": p.description, "default": p.default,
                    "minimum": p.minimum, "maximum": p.maximum, "choices": list(p.choices)} for p in self.params]}

    def input_schema(self):
        """JSON schema of the task's inputs (for MCP tool definitions)."""
        props = {"model": {"type": "string", "description": "model directory, datacard or workspace"},
                 "workdir": {"type": "string", "description": "output directory"}}
        props.update({p.name: p.schema() for p in self.params})
        if "extra_args" in props:
            props[COMBINE_ARGS_ALIAS] = {"type": "string", "description": "alias of extra_args"}
        return {"type": "object", "properties": props, "required": ["model"], "additionalProperties": False}


def _p(name, description, kind="number", default=None, **kw):
    return ParamSpec(name, description, kind, default, **kw)


CL = _p("cl", "confidence level of the limit", default=0.90, minimum=0.5, maximum=0.9999)
R_MIN = _p("r_min", "lower bound of the signal strength (default: the model's POI range)")
R_MAX = _p("r_max", "upper bound of the signal strength (default: the model's POI range)")
SETP = _p("set_parameters", "extra Combine --setParameters, e.g. 'a=1,b=2'", "text", "")
FREEZE = _p("freeze", "parameters/groups to freeze (comma list; 'allConstrainedNuisances' for statistics only)", "text", "")
EXTRA = _p("extra_args", "extra Combine arguments, quoted as one string (shell quoting), applied to the task's own options (a user "
           "option replaces the task's occurrence of it); also accepted as 'combine_args'", "text", "")
TIMEOUT = _p("timeout", "timeout of each Combine call [s]", "int", 300, minimum=1)

POI = _p("poi", "signal-strength parameter to report, for models with several POIs (default: the first POI of the model)", "text", "")
OTHER_POIS = _p("other_pois", "the model's other POIs: fix = set to 0 and frozen (each POI alone), float = start at 0 and profiled", "text", "fix",
                choices=("fix", "float"))
TOYS_JOBS = _p("jobs", "cores used: parallel grid points / forked toys / scan points (the MCP core budget reserves this many)", "int", 1, minimum=1, maximum=20)

MASK = _p("mask_channels", "channels left out of the fit (comma list; Combine channel masks), e.g. the signal region alone of a model with control regions", "text", "")

LIMIT_METRICS = ("limit_obs", "limit_exp_m2", "limit_exp_m1", "limit_exp_0", "limit_exp_p1", "limit_exp_p2")

TASKS = {t.name: t for t in (
    TaskSpec("limits", "Expected (Asimov/blind) and observed upper limits on the signal strength.", studies.limits,
             (MASK, CL, _p("data", "asimov: background-only Asimov data (the observed limit is then the median expected); blind: expected only; observed: the data in the card",
                     "text", "asimov", choices=("asimov", "blind", "observed")),
              R_MIN, R_MAX, _p("expect_signal", "signal strength of the Asimov data", default=0.), FREEZE, SETP, EXTRA, TIMEOUT,
              POI, OTHER_POIS, _p("all_pois", "models with several POIs: run every POI in turn (limits_by_poi, limit_<quantile>__<poi>)", "bool", False)),
             LIMIT_METRICS),
    TaskSpec("significance", "Expected discovery significance (Asimov data with a given signal strength) or observed significance.",
             studies.significance,
             (_p("signal_strength", "signal strength of the Asimov data", default=1.0),
              _p("data", "asimov or observed", "text", "asimov", choices=("asimov", "observed")), R_MIN,
              _p("r_max", "upper bound of the signal strength (default: 20 x signal_strength for Asimov data, retried "
                 "narrower if Z = 0)"), FREEZE, SETP, EXTRA, TIMEOUT, POI, OTHER_POIS,
              _p("method", "asymptotic (profile likelihood) or hybridnew (p-value from toys: Combine HybridNew, LHC-significance)", "text", "asymptotic",
                 choices=("asymptotic", "hybridnew")),
              _p("toys", "hybridnew: number of toys", "int", 1000, minimum=0, maximum=1000000),
              _p("seed", "hybridnew: random seed", "int", 123456),
              _p("jobs", "hybridnew: forked processes (cores used)", "int", 1, minimum=1, maximum=20),
              _p("test_statistic", "hybridnew: Combine --testStat instead of the LHC-significance mode", "text", "",
                 choices=("", "LEP", "TEV", "LHC", "Profile"))),
             ("significance_exp", "pvalue_exp", "significance_obs", "pvalue_obs", "significance_err", "pvalue_err")),
    TaskSpec("livetime_scan", "Expected limit versus exposure scale factor, through the frozen 'yieldScale' rate parameter.",
             studies.livetime_scan,
             (_p("scales", "comma list of scale factors (overrides min_scale/max_scale/step)", "text", ""),
              _p("min_scale", "first scale factor", default=0.5, minimum=1e-6), _p("max_scale", "last scale factor", default=2.0),
              _p("step", "scale factor step", default=0.5, minimum=1e-6),
              _p("gen_model", "model that generates the background-only Asimov data (default: the fitted model)", "text", ""),
              CL, _p("jobs", "scan points run in parallel (each is one core)", "int", 1, minimum=1, maximum=20),
              _p("nominal_weeks", "running time of scale 1 [weeks]; 1 labels the axis by scale factor", default=1.0, minimum=1e-6),
              _p("reference_limit", "reference limit; adds improvement = reference/expected (0: off)", default=0.0),
              R_MIN, R_MAX, SETP, FREEZE, EXTRA, TIMEOUT,
              _p("scale_parameter", "name of the exposure rate parameter", "text", "yieldScale")),
             ("scales", "limits_exp_0", "nominal_scale", "n_points", "n_failed", "improvement") + LIMIT_METRICS),
    TaskSpec("fit_range_scan", "Expected limit versus the fit range of an observable (mu2ecombine.narrow_model).", studies.fit_range_scan,
             (_p("channels", "channels to narrow (comma list; default: the first channel)", "text", ""),
              _p("low_edges", "lower range edges (comma list)", "text", ""), _p("high_edges", "upper range edges (comma list)", "text", ""),
              CL, _p("jobs", "ranges run in parallel (each is one core)", "int", 1, minimum=1, maximum=20),
              R_MIN, R_MAX, SETP, FREEZE, EXTRA, TIMEOUT),
             ("best_low", "best_high", "limit_exp_0_best", "n_ranges", "n_failed") + LIMIT_METRICS),
    TaskSpec("bias_test", "Signal-strength bias test: toys from a model fit with the same or another model; pull mean and width.",
             studies.bias_test,
             (_p("fit_model", "model the toys are fit with (default: the generating model: closure test)", "text", ""),
              _p("toys", "number of toys", "int", 100, minimum=2), _p("seed", "random seed", "int", 123456),
              _p("expect_signal", "signal strength the toys are generated with", default=0.),
              _p("r_range", "fit range [-r_range, r_range] of the signal strength (default: the POI maximum)"),
              _p("err_mode", "error used for the pull", "text", "asymmetric", choices=("asymmetric", "symmetric", "hi", "lo")),
              _p("gen_params", "--setParameters of the generation", "text", ""), _p("fit_params", "--setParameters of the fit", "text", ""),
              _p("gen_args", "extra Combine arguments of the generation", "text", ""), _p("fit_args", "extra Combine arguments of the fit", "text", ""),
              _p("extra_args", "extra Combine arguments of both the generation and the fit (after gen_args/fit_args); "
                 "also accepted as 'combine_args'", "text", ""),
              FREEZE, TIMEOUT, _p("skip_bad_fits", "0 = use all fits, 1 = also drop fits with asymmetric errors (ratio > 2), 2 = also drop failed fits (as mumep_ana's plot_combine_fits.C)", "int", 2, minimum=0, maximum=2),
              POI, OTHER_POIS),
             ("pull_mean", "pull_width", "pull_mean_err", "pull_width_err", "r_bias", "r_mean", "n_good", "n_toys", "pull_median", "pull_fit_mean",
              "pull_fit_mean_err", "pull_fit_width", "pull_fit_width_err", "r_median", "r_q16", "r_q84")),
    TaskSpec("bias_scan", "Bias test at several injected signal strengths (a comma list): pull mean/width and r bias versus injected r, figure bias_scan.png. Uses `jobs` cores.",
             studies.bias_scan,
             (_p("injected", "comma list of injected signal strengths", "text", "0,1,2,5"),
              _p("fit_model", "model the toys are fit with (default: the generating model)", "text", ""),
              _p("toys", "toys per injected value", "int", 100, minimum=2), _p("seed", "random seed (point i uses seed + i)", "int", 123456),
              _p("r_range", "fit range [-r_range, r_range] of the signal strength (default: the POI maximum)"),
              _p("err_mode", "error used for the pull", "text", "asymmetric", choices=("asymmetric", "symmetric", "hi", "lo")),
              _p("gen_params", "--setParameters of the generation", "text", ""), _p("fit_params", "--setParameters of the fit", "text", ""),
              _p("gen_args", "extra Combine arguments of the generation", "text", ""), _p("fit_args", "extra Combine arguments of the fit", "text", ""),
              _p("extra_args", "extra Combine arguments of both the generation and the fit; also accepted as 'combine_args'", "text", ""),
              FREEZE, TIMEOUT, _p("skip_bad_fits", "0 = use all fits, 1 = also drop fits with asymmetric errors (ratio > 2), 2 = also drop failed fits (as mumep_ana's plot_combine_fits.C)", "int", 2, minimum=0, maximum=2),
              POI, OTHER_POIS, TOYS_JOBS),
             ("max_abs_pull_mean", "max_abs_r_bias", "max_pull_width_dev", "n_points", "n_failed")),
    TaskSpec("envelope_scan", "Signal-strength likelihood scans for each function of a discretely profiled envelope and the profiled index.",
             studies.envelope_scan,
             (_p("index", "discrete parameter (default: the only one)", "text", ""), _p("npdfs", "number of envelope functions (default: read from the workspace)", "int", 0, minimum=0),
              _p("r_range", "scan r in [-r_range, r_range] (default: the POI maximum)"), _p("points", "grid points", "int", 20, minimum=3),
              EXTRA, TIMEOUT),
             ("n_functions", "best_function", "best_fit_r_total", "envelope_max_deviation")),
    TaskSpec("fit_diagnostics", "Signal+background fit (Combine FitDiagnostics) with pre-/post-fit stack figures per channel and a nuisance pull figure.",
             studies.fit_diagnostics,
             (_p("signal_strength", "signal strength of the Asimov data", default=1.0),
              _p("data", "asimov: Asimov data with signal_strength signal; observed: the data in the card", "text", "asimov",
                 choices=("asimov", "observed")), R_MIN, R_MAX, FREEZE, SETP, EXTRA, TIMEOUT),
             ("r_fit", "r_err_lo", "r_err_hi", "fit_status", "n_nuisances")),
    TaskSpec("compare_models", "Compare two written models (this one and `other`): cards, rates, fits, shapes bin by bin, workspace parameters.",
             studies.compare_models,
             (_p("other", "the model directory to compare with (this model is A, `other` is B)", "text", ""),
              _p("rel_tol", "relative tolerance: a and b agree if |b-a| <= abs_tol + rel_tol*max(|a|,|b|)", default=1e-6, minimum=0.),
              _p("abs_tol", "absolute tolerance (see rel_tol)", default=1e-12, minimum=0.),
              _p("max_listed", "differences listed per section in compare.json", "int", 8, minimum=0)),
             ("identical", "n_card_files_differing", "n_card_files_reordered", "n_rate_diffs", "max_rate_rel_diff", "n_fit_diffs",
              "n_shape_diffs", "max_shape_rel_diff", "n_param_diffs", "max_param_rel_diff", "max_dataset_rel_diff",
              "max_pdf_rel_diff"), uses_combine=False),
    TaskSpec("parameter_scan", "Profile-likelihood scan of one parameter (MultiDimFit grid), optionally with channels masked: best fit and 68/95% intervals.",
             studies.parameter_scan,
             (_p("parameter", "the parameter to scan (a nuisance, rate parameter or the signal strength)", "text", ""),
              _p("scan_min", "lower end of the scan range"), _p("scan_max", "upper end of the scan range"),
              _p("points", "grid points", "int", 41, minimum=3),
              _p("signal_strength", "signal strength of the Asimov data", default=0.),
              _p("data", "asimov: background-only Asimov data (r = signal_strength); observed: the data in the card", "text", "asimov",
                 choices=("asimov", "observed")), MASK, FREEZE, SETP,
              _p("ranges", "extra --setParameterRanges entries 'a=lo,hi:b=lo,hi' (the scan range of the parameter is added)", "text", ""),
              EXTRA, _p("timeout", "timeout of the Combine call [s]", "int", 600, minimum=1), _p("plots", "write parameter_scan.png", "bool", True)),
             ("parameter", "best", "lo68", "hi68", "err_lo68", "err_hi68", "lo95", "hi95", "err_lo95", "err_hi95", "n_points")),
    TaskSpec("selection_test", "Expected limit with an extra cut on a Mu2eEvtAna selection set, re-filled from the per-event trees (`model` is a config-builder JSON config): "
             "re-fills the sample files into <out>/hists, builds the model with the new set, runs the limits.", studies.selection_test,
             (_p("refill", "JSON list of {in_set, out_set, cut} (several sets, e.g. a signal set and its CRV-tagged set); cut = C++ expression of the tree branch names", "text", ""),
              _p("in_set", "set whose tree is cut (with out_set and cut, one more refill spec)", "text", ""),
              _p("out_set", "new set number (must not exist in the files)", "text", ""),
              _p("cut", "C++ expression of the tree branch names, ANDed with the set's own selection, e.g. 'trk_t0 > 700'", "text", ""),
              _p("overrides", "config builder overrides, 'key=value key=value' (hist_dir selects the input directory)", "text", ""),
              _p("copy_variations", "allow a config that reads sys_<set> variations of a re-filled set: they are copied from the original set (with a warning), not re-filled", "bool", False),
              _p("overwrite", "replace an out_set that already exists in the input files", "bool", False),
              _p("keep", "what the re-filled files hold: minimal = Ana/data (Norm), the Ana/sets and Ana/selection_config records, the new sets and the histogram directories the config reads; all = a full copy of each input file plus the new sets", "text", "minimal", choices=("minimal", "all")),
              _p("keep_sets", "keep=minimal: extra Ana/Hist directories (names like trk_10) or set ids to keep, comma separated", "text", ""),
              MASK, CL, _p("data", "asimov, blind or observed (as limits)", "text", "asimov", choices=("asimov", "blind", "observed")),
              R_MIN, R_MAX, _p("expect_signal", "signal strength of the Asimov data", default=0.), FREEZE, SETP, EXTRA, TIMEOUT),
             LIMIT_METRICS),   # also in metadata: eff_/n_in_/n_out_/entries_/sumw_<sample>_<out_set>, yield_<channel>_<process>
    TaskSpec("optimize_selection", "Cut optimization on the per-event trees of the config's sample files (`model` is a config-builder JSON config): "
             "greedy/multi-start/refined search of a figure of merit with an even/odd train/test split; writes candidates.json and a "
             "mu2eevtana.selections/1 file (docs/optimize.md); optionally checks the best candidates with selection_test.", studies.optimize_selection,
             (_p("variables", "JSON list of variable declarations {var|branch, type lower|upper|both|veto|veto_window|discrete, range [lo, hi], step, side, condition} or the path of a JSON file with it", "text", ""),
              _p("in_set", "selection set whose trs_<set>/tree is read (default: the set of the config's channel)", "text", ""),
              _p("window", "signal region on the observable, 'lo,hi' (default: the observable range of the config's channel)", "text", ""),
              _p("observable", "tree branch of the signal-region window", "text", "trk_p"),
              _p("fom", "figure of merit", "text", "s_over_sqrt_b", choices=("s_over_sqrt_b", "asimov_z", "punzi", "expected_ul")),
              _p("step", "greedy step: maximum signal-efficiency loss of one tightening", default=0.01, minimum=1e-6, maximum=0.5),
              _p("end_eff", "the greedy path stops when the signal efficiency falls below this", default=0.3, minimum=0., maximum=1.),
              _p("n_random", "randomized greedy starts, each refined", "int", 5, minimum=0, maximum=200),
              _p("n_grid", "random grid points of the efficiency-rejection scan (0: off)", "int", 0, minimum=0, maximum=1000000),
              _p("split", "optimize on the even-numbered events and evaluate on the odd ones", "bool", True),
              _p("top_n", "candidates kept and written to selections.json", "int", 5, minimum=1, maximum=100),
              _p("seeds", "JSON list of starting selections {variable: [lo, hi]}", "text", ""),
              _p("samples", "restrict to these samples (comma list; default: all enabled samples)", "text", ""),
              _p("flat_samples", "background samples treated as flat in the observable: taken over flat_window, scaled to the window width (comma list)", "text", ""),
              _p("flat_window", "'lo,hi' of the wider window of the flat samples", "text", ""),
              _p("sidebands", "JSON list of [lo, hi] sidebands whose background events give the background uncertainty (needs sideband_extrap)", "text", ""),
              _p("sideband_extrap", "extrapolation factor k of sigma_B / B = k / sqrt(N_sideband) (no default: from the background model)"),
              _p("overrides", "config builder overrides, 'key=value key=value'", "text", ""),
              _p("base_selections", "JSON selection file whose set base_set is prepended to the cuts of every written set", "text", ""),
              _p("base_set", "id or name of the set of base_selections", "text", ""),
              _p("first_id", "id of the first written set (the others follow); must not clash with ids the analyzer books", "int", 9500, minimum=0, maximum=9999),
              _p("name_prefix", "prefix of the written set and cut names", "text", "opt"),
              _p("check_top_n", "run selection_test (refill, model, limits) on the best N candidates; one refill pass for all of them (minimal output files)", "int", 0, minimum=0, maximum=20),
              _p("check_out_set", "set number the checks write into the refilled copies (default: the first unused number from 5000)", "text", ""),
              _p("jobs", "checks: models and limits built in parallel (one process and one Combine thread each)", "int", 2, minimum=1, maximum=8),
              CL, _p("data", "asimov, blind or observed (as limits), for the checks", "text", "asimov", choices=("asimov", "blind", "observed")),
              _p("preselection", "fixed cuts applied to all samples before optimizing: 'legacy' (default: the cuts of optimize_selection_fast.C: charge, weight > 0, trigger, and for mumem opa == 0, ntsda == 0, t0 > 500, not the CRV tag), 'none', or a JSON list of cuts (the string \"legacy\" inside the list expands to the defaults); docs/optimize.md", "text", "legacy"),
              _p("flavour", "signal flavour of the legacy preselection (charge sign; mumem-only cuts): mumem, mumep, or auto (from the signal sample names; an error if unclear)", "text", "auto", choices=("auto", "mumem", "mumep")),
              _p("max_entries", "weight-preserving thinning: a number (signal samples only; legacy macro: 100000) or a JSON object {sample|signal|background|all: n}; the first n tree entries of the sample are read and its weights scaled by N_total/n (default: no thinning)", "text", ""),
              _p("outputs", "legacy-style output files in the work directory: comma list of roc (roc.png, roc_grid.png), validation (cut_validation.txt, cut_validation_c<rank>.txt), summary (summary.txt), strings (cut_strings.txt, top_candidates.txt), or all / none", "text", "all"),
              _p("crosscheck_top_n", "recompute S, B and the per-sample yields of the best N candidates from the trees with ROOT RDataFrame and the C++ cut strings (crosscheck.txt; a mismatch is a warning); 0 = off", "int", 1, minimum=0, maximum=100),
              MASK, EXTRA, TIMEOUT),
             ("fom_train", "fom_test", "fom_full", "s", "b", "eff", "fom_baseline", "n_candidates")),   # with check_top_n also: limit_exp_0_c<rank>, best_limit_exp_0, limit_exp_0
    TaskSpec("hybrid_limits", "Toy-based CLs upper limit (Combine HybridNew, frequentist toys; settings of mumep_ana's cls_toys.sh): adaptive search or a "
             "merged grid with expected bands. Uses `jobs` cores.", studies.hybrid_limits,
             (CL, _p("data", "asimov: background-only Asimov data (the limit is then the median expected); observed: the data in the card", "text", "asimov",
                     choices=("asimov", "observed")),
              _p("expect_signal", "signal strength of the Asimov data", default=0.),
              _p("r_min", "lower bound of the signal strength", default=0.),
              _p("r_max", "upper bound (default: 5 x the asymptotic median limit, capped by the model range)"),
              _p("toys", "adaptive: toys per iteration (0: Combine's default); grid: toys per grid point (required)", "int", 0, minimum=0, maximum=1000000),
              _p("mode", "adaptive: one HybridNew search; grid: fixed signal strengths run in parallel, merged (observed limit + expected bands)", "text", "adaptive",
                 choices=("adaptive", "grid")),
              _p("n_points", "grid: number of signal strengths in (r_min, r_max]", "int", 8, minimum=2, maximum=200),
              _p("points", "grid: comma list of signal strengths (replaces n_points)", "text", ""),
              _p("seed", "random seed (grid points use seed + index)", "int", 123456), TOYS_JOBS,
              _p("lhc_mode", "Combine --LHCmode", "text", "LHC-limits", choices=("LHC-limits", "LHC-significance", "LHC-freq")),
              _p("test_statistic", "Combine --testStat (replaces lhc_mode)", "text", "", choices=("", "LEP", "TEV", "LHC", "Profile")),
              _p("cls_acc", "absolute accuracy on CLs of the adaptive search", default=0.005, minimum=0.),
              FREEZE, SETP, EXTRA, _p("timeout", "timeout of each Combine call [s]", "int", 1800, minimum=1), POI, OTHER_POIS),
             ("limit_obs", "limit_obs_err", "limit_exp_m2", "limit_exp_m1", "limit_exp_0", "limit_exp_p1", "limit_exp_p2",
              "asymptotic_limit_exp_0", "r_max_used")),
    TaskSpec("cut_and_count", "Cut-and-count (counting model) limits and significance, all uncertainties and statistics only, optionally toys (HybridNew) "
             "and the comparison with the shape model; `model` is a shape model directory with a cc/ counting model, a counting model/card, or "
             "(with `yields`) ignored.", studies.cut_and_count,
             (CL, _p("data", "asimov: background-only Asimov data; blind: expected only; observed: the data in the card", "text", "asimov",
                     choices=("asimov", "blind", "observed")),
              _p("expect_signal", "signal strength of the Asimov data", default=0.),
              _p("signal_strength", "signal strength of the Asimov data of the significance", default=1.0),
              R_MIN, R_MAX, _p("stat_only", "also run with the constrained nuisances frozen (statistics only)", "bool", True),
              _p("significance_too", "also compute the Asimov significance", "bool", True),
              _p("compare_shape", "also run the shape model next to the counting model (the table of mumep_ana's selection_comparisons.py)", "bool", False),
              _p("toys", "> 0: also the toy-based CLs limit (HybridNew); toys per iteration/grid point", "int", 0, minimum=0, maximum=1000000),
              _p("hybrid_mode", "toy limit mode: adaptive or grid (see hybrid_limits)", "text", "adaptive", choices=("adaptive", "grid")),
              _p("cls_acc", "toy limit: absolute accuracy on CLs of the adaptive search", default=0.005, minimum=0.),
              _p("seed", "toy random seed", "int", 123456), TOYS_JOBS,
              _p("yields", "JSON {signal, signal_unc, backgrounds: {name: rate | {rate, unc}}, observed}: a counting model from yields (then `model` is ignored)", "text", ""),
              _p("cc_dir", "name of the counting model subdirectory of a shape model directory", "text", "cc"),
              FREEZE, SETP, EXTRA, TIMEOUT, POI, OTHER_POIS),
             LIMIT_METRICS + ("limit_exp_0_stat_only", "significance_exp", "significance_exp_stat_only", "systematic_degradation", "limit_exp_0_shape",
                              "limit_exp_0_shape_stat_only", "cc_to_shape_ratio", "limit_hybrid", "limit_hybrid_err", "reference_br", "br_exp_0")),
    TaskSpec("nuisance_comparison", "Expected limit with all nuisances profiled versus nuisances frozen (statistics only).",
             studies.nuisance_comparison,
             (_p("freeze", "what to freeze in the second fit", "text", "allConstrainedNuisances"), CL, R_MIN, R_MAX, SETP, EXTRA, TIMEOUT),
             ("limit_exp_0", "limit_exp_0_full", "limit_exp_0_frozen", "systematic_degradation")),
)}


def run_task(name, model, workdir=None, params=None):
    """Run a task: validated parameters, result contract out, never raises."""
    spec = TASKS.get(name)
    if spec is None:
        return result("error", f"unknown task '{name}'; available: {sorted(TASKS)}")
    try:
        kwargs = spec.prepare(params)
    except ParamError as e:
        return result("error", str(e))
    workdir = workdir or os.path.join(os.getcwd(), f"mu2estat_{name}")
    try:
        return spec.func(model, workdir, **kwargs)
    except Exception as e:   # the study wrapper already catches; this guards the wrapper itself
        return result("error", f"{type(e).__name__}: {e}")


def check_registry():
    """Problems of the registry (names/defaults not matching the study functions); empty when consistent."""
    problems = []
    for name, spec in TASKS.items():
        sig = inspect.signature(getattr(spec.func, "__wrapped__", spec.func))
        fn = {n: p.default for n, p in sig.parameters.items() if n not in ("model", "workdir")}
        names = {p.name for p in spec.params}
        if set(fn) != names:
            problems.append(f"{name}: spec parameters {sorted(names)} != function parameters {sorted(fn)}")
            continue
        for p in spec.params:
            if p.default != fn[p.name]:
                problems.append(f"{name}.{p.name}: spec default {p.default!r} != function default {fn[p.name]!r}")
    return problems
