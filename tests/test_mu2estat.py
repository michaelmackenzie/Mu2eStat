"""mu2estat tests: python -m unittest discover -s tests   (in the Combine environment; see env/README.md).

Short end-to-end runs of Combine on the toy builder in examples/. Outputs go to a temporary directory
(set MU2ESTAT_TEST_DIR to keep them in a directory of your choice)."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)

from mu2estat import builders, env, runner  # noqa: E402
from mu2estat.tasks import TASKS, ParamError, check_registry, run_task  # noqa: E402

TOY = os.path.join(ROOT_DIR, "examples", "toy_builder.py")
HAVE_COMBINE = shutil.which("combine") is not None and shutil.which("text2workspace.py") is not None
needs_combine = unittest.skipUnless(HAVE_COMBINE, "needs a Combine environment")

_tmp = None
_models = {}


def tmpdir():
    global _tmp
    if _tmp is None:
        base = os.environ.get("MU2ESTAT_TEST_DIR")
        if base:
            os.makedirs(base, exist_ok=True)
        _tmp = tempfile.mkdtemp(prefix="mu2estat_test_", dir=base)
    return _tmp


def tearDownModule():
    if _tmp and not os.environ.get("MU2ESTAT_TEST_DIR"):
        shutil.rmtree(_tmp, ignore_errors=True)


def toy_model(name="default", **params):
    """The toy model directory for these builder parameters (built once per test run)."""
    if name not in _models:
        _models[name] = builders.build_model(TOY, os.path.join(tmpdir(), "models", name), params)
    return _models[name]


def work(name):
    return os.path.join(tmpdir(), "work", name)


class TestEnvironment(unittest.TestCase):
    def test_report_keys(self):
        rep = env.environment_report(check_version=False)
        for k in ("backend", "combine", "text2workspace", "combine_library", "root_version", "modules", "ok", "problems"):
            self.assertIn(k, rep)

    @needs_combine
    def test_report_in_combine_env(self):
        rep = env.environment_report()
        self.assertTrue(rep["ok"], rep["problems"])
        self.assertEqual(rep["backend"], "local")
        self.assertTrue(os.path.isfile(rep["combine_library"]))
        self.assertRegex(rep["combine_version"] or "", r"^\d+\.\d+")
        self.assertTrue(rep["root_version"])

    def test_clear_error_without_combine(self):
        old = os.environ["PATH"]
        os.environ["PATH"] = ""
        try:
            self.assertFalse(env.environment_report(check_version=False)["ok"])
            with self.assertRaisesRegex(env.EnvironmentError_, "Combine environment"):
                env.find_tool("combine")
            r = runner.run_combine("x.root", "AsymptoticLimits", workdir=tmpdir())   # never raises
            self.assertFalse(r.ok)
            self.assertIn("Combine environment", r.error)
        finally:
            os.environ["PATH"] = old

    def test_invalid_backend(self):
        os.environ["MU2ESTAT_COMBINE_BACKEND"] = "bogus"
        try:
            with self.assertRaises(env.EnvironmentError_):
                env.backend()
            self.assertFalse(env.environment_report(check_version=False)["ok"])
        finally:
            del os.environ["MU2ESTAT_COMBINE_BACKEND"]

    def test_apptainer_command(self):
        os.environ["MU2ESTAT_COMBINE_BACKEND"] = "apptainer"
        try:
            if shutil.which("apptainer") or shutil.which("singularity"):
                cmd = env.wrap_command(["combine", "-M", "X", tmpdir()], cwd=tmpdir())
                self.assertIn("exec", cmd)
                self.assertIn(env.image(), cmd)
                self.assertEqual(cmd[-4:-2], ["combine", "-M"])
                self.assertIn(os.path.realpath(tmpdir()), ",".join(cmd))
            else:
                with self.assertRaises(env.EnvironmentError_):
                    env.wrap_command(["combine"])
        finally:
            del os.environ["MU2ESTAT_COMBINE_BACKEND"]

    @needs_combine
    def test_mu2ecombine_finds_library(self):
        from mu2ecombine.combine import find_library
        self.assertTrue(find_library() and os.path.isfile(find_library()))


class TestBuilders(unittest.TestCase):
    def test_coercion(self):
        self.assertEqual(builders.coerce_value("3", 1.5), 3.0)
        self.assertIsInstance(builders.coerce_value("3", 1.5), float)
        self.assertEqual(builders.coerce_value("3.7", 2), 3)
        self.assertIs(builders.coerce_value("true", False), True)
        self.assertEqual(builders.coerce_value("2"), 2)
        self.assertEqual(builders.coerce_value("abc"), "abc")
        with self.assertRaises(ValueError):
            builders.coerce_value("maybe", True)

    def test_parse_and_errors(self):
        self.assertEqual(builders.parse_params(["a=1", "b = x"]), {"a": "1", "b": "x"})
        with self.assertRaises(builders.BuilderError):
            builders.parse_params(["novalue"])
        with self.assertRaises(builders.BuilderError):
            builders.load_builder(os.path.join(tmpdir(), "missing.py"))
        bad = os.path.join(tmpdir(), "nobuild.py")
        with open(bad, "w") as f:
            f.write("x = 1\n")
        with self.assertRaisesRegex(builders.BuilderError, "no build"):
            builders.load_builder(bad)

    def test_defaults_from_signature(self):
        p = os.path.join(tmpdir(), "sigbuilder.py")
        with open(p, "w") as f:
            f.write("def build(outdir, a=1.5, n=3):\n    return outdir\n")
        m = builders.load_builder(p)
        self.assertEqual(builders.builder_defaults(m), {"a": 1.5, "n": 3})
        self.assertEqual(builders.coerce_params(m, {"a": "2", "n": "4"}), {"a": 2.0, "n": 4})

    @needs_combine
    def test_toy_builder(self):
        d = toy_model()
        for f in ("combined.txt", "model.json"):
            self.assertTrue(os.path.isfile(os.path.join(d, f)))
        with open(os.path.join(d, "combined.txt")) as f:
            text = f.read()
        self.assertIn("yieldScale rateParam", text)
        self.assertIn("lumi lnN", text)
        self.assertIn("pscale shape", text)
        with self.assertRaises(builders.BuilderError):   # unknown builder parameter
            builders.build_model(TOY, os.path.join(tmpdir(), "models", "bad"), {"nonsense": "1"})


class TestScanIntervals(unittest.TestCase):
    """parameter_scan's interval from a 2*deltaNLL curve (no Combine needed)."""

    def test_interval(self):
        import numpy as np
        from mu2estat.studies.parameter_scan import interval
        x = np.linspace(-4., 4., 81)
        self.assertEqual(interval(x, (x - 1.) ** 2, 1.)[0] is not None, True)
        lo, hi = interval(x, (x - 1.) ** 2, 1.)
        self.assertAlmostEqual(lo, 0., places=6)
        self.assertAlmostEqual(hi, 2., places=6)
        self.assertEqual(interval(x, np.maximum(x, 0.) ** 2, 1.), (None, 1.0))     # flat on the left: open interval
        self.assertEqual(interval(x, np.full(81, 0.), 1.), (None, None))


class TestRegistry(unittest.TestCase):
    def test_consistent_with_functions(self):
        self.assertEqual(check_registry(), [])

    def test_names_and_schemas(self):
        self.assertGreaterEqual(set(TASKS), {"limits", "significance", "livetime_scan", "fit_range_scan", "bias_test",
                                             "envelope_scan", "nuisance_comparison"})
        for name, t in TASKS.items():
            self.assertEqual(name, t.name)
            self.assertTrue(t.description and t.metrics)
            schema = t.input_schema()
            self.assertEqual(schema["required"], ["model"])
            self.assertEqual(set(schema["properties"]) - {"model", "workdir", "combine_args"}, {p.name for p in t.params})
            json.dumps(t.to_dict())

    def test_parameter_validation(self):
        t = TASKS["limits"]
        self.assertEqual(t.prepare({"cl": "0.95"}), {"cl": 0.95})
        for bad in ({"cl": "2"}, {"nonsense": 1}, {"data": "maybe"}, {"cl": "abc"}):
            with self.assertRaises(ParamError):
                t.prepare(bad)

    def test_never_raises(self):
        r = run_task("limits", os.path.join(tmpdir(), "no_such_model"), work("bad"))
        self.assertEqual(r["status"], "error")
        self.assertEqual(set(r), {"status", "files", "message", "metadata"})
        self.assertEqual(run_task("nonsense", "x")["status"], "error")
        self.assertEqual(run_task("limits", "x", params={"cl": "9"})["status"], "error")


@needs_combine
class TestParsers(unittest.TestCase):
    """Parsers on real Combine outputs."""

    @classmethod
    def setUpClass(cls):
        d = toy_model()
        cls.dir = work("parsers")
        from mu2estat.studies._common import resolve_model, workspace_for
        info = resolve_model(d)
        cls.ws = workspace_for(info, cls.dir)

    def test_asymptotic_limits(self):
        r = runner.run_combine(self.ws, "AsymptoticLimits", ["-t", "-1", "--cl", "0.9"], "al", self.dir)
        self.assertTrue(r.ok, r.log_tail())
        self.assertGreater(r.elapsed, 0)
        self.assertTrue(os.path.isfile(r.log_path))
        lim = runner.parse_asymptotic_limits(r.root_file)
        self.assertEqual(set(lim), {"obs", "exp_m2", "exp_m1", "exp_0", "exp_p1", "exp_p2"})
        self.assertTrue(lim["exp_m2"] < lim["exp_m1"] < lim["exp_0"] < lim["exp_p1"] < lim["exp_p2"])

    def test_blind_has_no_observed(self):
        r = runner.run_combine(self.ws, "AsymptoticLimits", ["--run", "blind"], "blind", self.dir)
        self.assertNotIn("obs", runner.parse_asymptotic_limits(r.root_file))

    def test_significance(self):
        r = runner.run_combine(self.ws, "Significance", ["-t", "-1", "--expectSignal", "5"], "sig", self.dir)
        self.assertTrue(r.ok, r.log_tail())
        self.assertGreater(runner.parse_significance(r.root_file), 1.)

    def test_multidimfit(self):
        r = runner.run_combine(self.ws, "MultiDimFit", ["-t", "-1", "--expectSignal", "1", "--algo", "grid", "--points", "9",
                                                         "--rMin", "0", "--rMax", "4", "--freezeParameters", "yieldScale"], "mdf", self.dir)
        self.assertTrue(r.ok, r.log_tail())
        m = runner.parse_multidimfit(r.root_file)
        self.assertEqual(m["rows"], 10)               # best fit + 9 grid points
        self.assertAlmostEqual(m["best"]["r"], 1., delta=0.3)
        self.assertAlmostEqual(min(m["grid"]["deltaNLL"]), 0., delta=0.05)

    def test_fit_diagnostics_and_toys(self):
        r = runner.run_combine(self.ws, "FitDiagnostics", ["-t", "-1", "--expectSignal", "1", "--rMin", "-5", "--rMax", "20",
                                                            "--freezeParameters", "yieldScale", "--cminDefaultMinimizerStrategy=1"],
                               "fd", self.dir)
        self.assertTrue(r.ok, r.log_tail())
        fd = runner.parse_fit_diagnostics(os.path.join(self.dir, "fitDiagnostics.fd.root"))
        self.assertEqual(fd["fit_s"]["status"], 0)
        self.assertAlmostEqual(fd["poi"]["r"]["value"], 1., delta=0.5)
        self.assertIn("pscale", fd["pulls"])
        self.assertLess(abs(fd["pulls"]["pscale"]["pull"]), 0.5)   # Asimov data: pulls vanish
        g = runner.run_combine(self.ws, "GenerateOnly", ["-t", "7", "--saveToys", "-s", "11", "--freezeParameters", "yieldScale"],
                               "gen", self.dir)
        self.assertTrue(g.ok, g.log_tail())
        self.assertEqual(runner.count_toys(g.root_file), 7)

    def test_failure_is_returned(self):
        r = runner.run_combine(self.ws, "AsymptoticLimits", ["--nonexistentOption"], "fail", self.dir)
        self.assertFalse(r.ok)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("unrecognised", r.log_tail(40))

    def test_timeout_is_returned(self):
        r = runner.run_combine(self.ws, "HybridNew", ["--LHCmode", "LHC-limits", "-T", "100000"], "slow", self.dir, timeout=1)
        self.assertFalse(r.ok)
        self.assertIn("timed out", r.error)


@needs_combine
class TestStudies(unittest.TestCase):
    """The tasks end to end on the toy builder."""

    def test_limits_and_significance(self):
        lo = run_task("limits", toy_model("s1", signal_scale=1.), work("limits1"))
        hi = run_task("limits", toy_model("s3", signal_scale=3.), work("limits3"))
        for r in (lo, hi):
            self.assertEqual(r["status"], "success", r["message"])
            md = r["metadata"]
            self.assertTrue(set(TASKS["limits"].metrics) <= set(md), set(TASKS["limits"].metrics) - set(md))
            self.assertTrue(md["limit_exp_m2"] < md["limit_exp_m1"] < md["limit_exp_0"] < md["limit_exp_p1"] < md["limit_exp_p2"])
            self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(r["files"][-1]), "result.json")))
        self.assertAlmostEqual(lo["metadata"]["limit_exp_0"] / hi["metadata"]["limit_exp_0"], 3., delta=0.5)   # limit in units of the signal yield
        self.assertAlmostEqual(lo["metadata"]["limit_obs"], lo["metadata"]["limit_exp_0"], delta=0.06 * lo["metadata"]["limit_exp_0"])
        s = run_task("significance", toy_model("s1"), work("sig"), {"signal_strength": "5"})
        self.assertEqual(s["status"], "success", s["message"])
        self.assertGreater(s["metadata"]["significance_exp"], 1.)
        s2 = run_task("significance", toy_model("s1"), work("sig2"), {"signal_strength": "10"})
        self.assertGreater(s2["metadata"]["significance_exp"], s["metadata"]["significance_exp"])

    def test_significance_wide_poi_range(self):
        """A small signal in a wide model POI range: Combine 11.1 returns Z = 0 with --rMax 1000 on this model, so the
        task sizes the range to the signal (regression test)."""
        m = toy_model("wide", signal_scale=1., bkg_scale=0.2, control_region=0, poi_max=1000.)
        s = run_task("significance", m, work("sig_wide"), {"signal_strength": "1"})
        self.assertEqual(s["status"], "success", s["message"])
        self.assertGreater(s["metadata"]["significance_exp"], 1.)
        self.assertLessEqual(s["metadata"]["r_max_used"], 20.)

    def test_cl_changes_limit(self):
        a = run_task("limits", toy_model("s1"), work("cl90"), {"cl": "0.90", "data": "blind"})
        b = run_task("limits", toy_model("s1"), work("cl95"), {"cl": "0.95", "data": "blind"})
        self.assertEqual(a["status"], "success", a["message"])
        self.assertGreater(b["metadata"]["limit_exp_0"], a["metadata"]["limit_exp_0"])
        self.assertNotIn("limit_obs", a["metadata"])

    def test_auto_mc_stats_is_fast(self):
        """mc_stats(auto=True) (autoMCStats) models must run AsymptoticLimits quickly (it stalled on the old standalone builds)."""
        d = toy_model("auto", mc_stats_auto=1)
        with open(os.path.join(d, "combined.txt")) as f:
            self.assertIn("autoMCStats", f.read())
        r = run_task("limits", d, work("auto"), {"timeout": "120"})
        self.assertEqual(r["status"], "success", r["message"])
        self.assertLess(r["metadata"]["elapsed"], 60.)
        ref = run_task("limits", toy_model("s1"), work("noauto"))
        self.assertAlmostEqual(r["metadata"]["limit_exp_0"], ref["metadata"]["limit_exp_0"], delta=0.1 * ref["metadata"]["limit_exp_0"])

    def test_livetime_scan(self):
        r = run_task("livetime_scan", toy_model("s1"), work("livetime"), {"scales": "0.5,1,2", "jobs": "3"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertEqual(md["scales"], [0.5, 1., 2.])
        lims = md["limits_exp_0"]
        self.assertTrue(lims[0] > lims[1] > lims[2], lims)
        self.assertEqual(md["nominal_scale"], 1.)
        self.assertTrue(set(TASKS["livetime_scan"].metrics) - {"improvement"} <= set(md))
        self.assertTrue(any(f.endswith("sensitivity_vs_livetime.png") for f in r["files"]))
        # the model without the rate parameter is an error, not an exception
        own = os.path.join(tmpdir(), "norate")
        os.makedirs(own, exist_ok=True)
        shutil.copy(os.path.join(toy_model("s1"), "combined.txt"), own)
        for f in ("sr.txt", "cr.txt"):
            shutil.copy(os.path.join(toy_model("s1"), f), own)
        shutil.copytree(os.path.join(toy_model("s1"), "shapes"), os.path.join(own, "shapes"), dirs_exist_ok=True)
        with open(os.path.join(own, "combined.txt")) as f:
            lines = [l for l in f if "yieldScale" not in l]
        with open(os.path.join(own, "combined.txt"), "w") as f:
            f.writelines(lines)
        e = run_task("livetime_scan", own, work("norate"), {"scales": "1"})
        self.assertEqual(e["status"], "error")
        self.assertIn("yieldScale", e["message"])

    def test_fit_range_scan(self):
        r = run_task("fit_range_scan", toy_model("s1"), work("range"), {"low_edges": "100,102", "high_edges": "108,110", "jobs": "2"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertEqual(md["n_ranges"], 4)
        self.assertEqual(len(md["points"]), 4)
        self.assertTrue(all(p["limit_exp_0"] > 0 for p in md["points"]))
        self.assertIn(md["best_low"], (100., 102.))
        bad = run_task("fit_range_scan", toy_model("s1"), work("range_bad"), {"channels": "nosuch", "low_edges": "100", "high_edges": "108"})
        self.assertEqual(bad["status"], "error")

    def test_bias_test(self):
        r = run_task("bias_test", toy_model("s1"), work("bias"), {"toys": "30", "expect_signal": "2"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertGreaterEqual(md["n_good"], 20)
        self.assertLess(abs(md["pull_mean"]), 1.0)
        self.assertTrue(0.5 < md["pull_width"] < 1.6, md["pull_width"])
        self.assertTrue(set(TASKS["bias_test"].metrics) <= set(md))

    def test_pull_summary(self):
        import numpy as np
        from mu2estat.studies.bias_test import pull_summary
        rng = np.random.default_rng(1)
        n = 4000
        tree = {"r": rng.normal(1., 0.5, n), "rErr": np.full(n, 0.5), "rLoErr": np.full(n, -0.5), "rHiErr": np.full(n, 0.5),
                "fit_status": np.zeros(n)}
        tree["fit_status"][:100] = 3
        stats, pull, _ = pull_summary(tree, 1.0)
        self.assertEqual(stats["n_good"], n - 100)
        self.assertAlmostEqual(stats["pull_mean"], 0., delta=0.05)
        self.assertAlmostEqual(stats["pull_width"], 1., delta=0.05)

    def test_nuisance_comparison(self):
        r = run_task("nuisance_comparison", toy_model("s1"), work("nuis"))
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertTrue(set(TASKS["nuisance_comparison"].metrics) <= set(md))
        self.assertGreaterEqual(md["limit_exp_0_full"], md["limit_exp_0_frozen"] * 0.98)   # nuisances never help

    def test_limits_with_masked_channel(self):
        d = toy_model("cr", control_region=1)
        full = run_task("limits", d, work("mask_full"))
        sr = run_task("limits", d, work("mask_sr"), {"mask_channels": "cr"})
        for r in (full, sr):
            self.assertEqual(r["status"], "success", r["message"])
        self.assertEqual(sr["metadata"]["masked_channels"], ["cr"])
        # the control region constrains the free background rate: leaving it out cannot improve the limit
        self.assertGreaterEqual(sr["metadata"]["limit_exp_0"], 0.99 * full["metadata"]["limit_exp_0"])
        self.assertNotEqual(sr["metadata"]["limit_exp_0"], full["metadata"]["limit_exp_0"])
        for bad, text in (("nope", "unknown channels"), ("sr,cr", "every channel")):
            e = run_task("limits", d, work("mask_bad"), {"mask_channels": bad})
            self.assertEqual(e["status"], "error")
            self.assertIn(text, e["message"])

    def test_parameter_scan(self):
        d = toy_model("cr", control_region=1)
        both = run_task("parameter_scan", d, work("scan_both"), {"parameter": "k_bkg", "scan_min": "0.5", "scan_max": "1.5",
                                                                  "points": "21", "freeze": "r"})
        cr = run_task("parameter_scan", d, work("scan_cr"), {"parameter": "k_bkg", "scan_min": "0.5", "scan_max": "1.5",
                                                              "points": "21", "freeze": "r", "mask_channels": "sr"})
        for r in (both, cr):
            self.assertEqual(r["status"], "success", r["message"])
            md = r["metadata"]
            self.assertTrue(set(TASKS["parameter_scan"].metrics) <= set(md))
            self.assertAlmostEqual(md["best"], 1., delta=0.06)                 # Asimov data: the background rate is 1
            self.assertLess(md["err_lo68"], 0.)
            self.assertGreater(md["err_hi68"], 0.)
            self.assertLess(md["err_lo95"], md["err_lo68"])
            self.assertGreater(md["err_hi95"], md["err_hi68"])
        self.assertEqual(cr["metadata"]["masked_channels"], ["sr"])
        width = lambda r: r["metadata"]["hi68"] - r["metadata"]["lo68"]      # noqa: E731
        self.assertGreaterEqual(width(cr), width(both) * 0.99)             # one channel constrains it no better than two
        for params, text in (({}, "give parameter"), ({"parameter": "k_bkg"}, "scan_min < scan_max"),
                             ({"parameter": "k_bkg", "scan_min": "1", "scan_max": "0"}, "scan_min < scan_max")):
            e = run_task("parameter_scan", d, work("scan_bad"), params)
            self.assertEqual(e["status"], "error")
            self.assertIn(text, e["message"])

    def test_envelope_scan(self):
        d = toy_model("env", bkg_envelope=1)
        r = run_task("envelope_scan", d, work("env"), {"r_range": "10", "points": "8"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertEqual(md["n_functions"], 2)
        self.assertLess(md["envelope_max_deviation"], 0.5)   # the profiled curve follows the lowest function
        e = run_task("envelope_scan", toy_model("s1"), work("env_bad"))
        self.assertEqual(e["status"], "error")
        self.assertIn("discrete", e["message"])
        lim = run_task("limits", d, work("env_lim"))
        self.assertEqual(lim["status"], "success", lim["message"])


@needs_combine
class TestCLI(unittest.TestCase):
    def cli(self, *args):
        envv = dict(os.environ, PYTHONPATH=ROOT_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""))
        return subprocess.run([sys.executable, "-m", "mu2estat", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env=envv, cwd=tmpdir(), timeout=280)

    def test_list_describe_env(self):
        p = self.cli("list", "--json")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual({t["name"] for t in json.loads(p.stdout)}, set(TASKS))
        self.assertIn("limits", self.cli("list").stdout)
        d = self.cli("describe", "limits")
        self.assertEqual(d.returncode, 0)
        self.assertIn("limit_exp_0", d.stdout)
        self.assertEqual(self.cli("describe", "nonsense").returncode, 2)
        e = self.cli("env", "--json")
        self.assertEqual(e.returncode, 0, e.stdout)
        self.assertTrue(json.loads(e.stdout)["ok"])

    def test_build_and_run_json(self):
        out = os.path.join(tmpdir(), "cli")
        b = self.cli("build", "--builder", TOY, "--param", "signal_scale=2", "--out", os.path.join(out, "model"), "--json",
                     os.path.join(out, "build.json"))
        self.assertEqual(b.returncode, 0, b.stdout + b.stderr)
        with open(os.path.join(out, "build.json")) as f:
            built = json.load(f)
        self.assertEqual(built["status"], "success")
        model = built["metadata"]["model_dir"]
        self.assertEqual(built["metadata"]["pois"], {"r": [0, 50]})
        r = self.cli("run", "limits", "--model", model, "--out", os.path.join(out, "limits"), "--param", "cl=0.95",
                     "--json", os.path.join(out, "limits.json"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        with open(os.path.join(out, "limits.json")) as f:
            res = json.load(f)
        self.assertEqual(set(res), {"status", "files", "message", "metadata"})
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["metadata"]["cl"], 0.95)
        self.assertGreater(res["metadata"]["limit_exp_0"], 0)
        # one step: build with a builder and run
        c = self.cli("run", "significance", "--builder", TOY, "--build-param", "signal_scale=2", "--param", "signal_strength=5",
                     "--out", os.path.join(out, "chain"), "--json", os.path.join(out, "chain.json"))
        self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
        with open(os.path.join(out, "chain.json")) as f:
            self.assertGreater(json.load(f)["metadata"]["significance_exp"], 0)

    def test_errors_are_json(self):
        out = os.path.join(tmpdir(), "cli_err.json")
        p = self.cli("run", "limits", "--model", os.path.join(tmpdir(), "nothing"), "--out", os.path.join(tmpdir(), "cli_err"),
                     "--json", out)
        self.assertEqual(p.returncode, 1)
        with open(out) as f:
            self.assertEqual(json.load(f)["status"], "error")
        p = self.cli("run", "limits", "--model", "x", "--param", "cl=7", "--json", out)
        self.assertEqual(p.returncode, 1)
        p = self.cli("build", "--builder", os.path.join(tmpdir(), "nope.py"), "--out", os.path.join(tmpdir(), "x"), "--json", out)
        self.assertEqual(p.returncode, 1)


if __name__ == "__main__":
    unittest.main()
