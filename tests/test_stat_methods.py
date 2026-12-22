"""Cut-and-count, HybridNew, bias-study parity and multi-POI tests (short Combine runs on toy models; small toy counts)."""

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)

from mu2estat import builders, runner  # noqa: E402
from mu2estat.studies import _bias_plot  # noqa: E402
from mu2estat.studies._common import apply_extra, resolve_model  # noqa: E402
from mu2estat.studies.cut_and_count import write_yields_card  # noqa: E402
from mu2estat.tasks import TASKS, check_registry, run_task  # noqa: E402

TOY = os.path.join(ROOT_DIR, "examples", "toy_builder.py")
TOY2 = os.path.join(ROOT_DIR, "examples", "toy_multi_poi.py")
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
        _tmp = tempfile.mkdtemp(prefix="mu2estat_methods_", dir=base)
    return _tmp


def tearDownModule():
    if _tmp and not os.environ.get("MU2ESTAT_TEST_DIR"):
        shutil.rmtree(_tmp, ignore_errors=True)


def model(name, builder=TOY, **params):
    if name not in _models:
        _models[name] = builders.build_model(builder, os.path.join(tmpdir(), "models", name), params)
    return _models[name]


def work(name):
    return os.path.join(tmpdir(), "work", name)


def tree(n=2000, r_true=1., sigma=0.5, seed=1):
    rng = np.random.default_rng(seed)
    return {"r": rng.normal(r_true, sigma, n), "rErr": np.full(n, sigma), "rLoErr": np.full(n, sigma), "rHiErr": np.full(n, sigma),
            "fit_status": np.zeros(n)}


class TestBiasAnalysis(unittest.TestCase):
    """The statistics of mumep_ana's plot_combine_fits.C."""

    def test_unit_gaussian_pulls(self):
        st, r, pull = _bias_plot.analyze_toys(tree(), 1., "r", "asymmetric", 0, -10., 10.)
        self.assertEqual(st["n_good"], 2000)
        self.assertAlmostEqual(st["pull_mean"], 0., delta=0.08)
        self.assertAlmostEqual(st["pull_width"], 1., delta=0.05)
        self.assertAlmostEqual(st["pull_fit_mean"], 0., delta=0.1)
        self.assertAlmostEqual(st["pull_fit_width"], 1., delta=0.08)
        self.assertAlmostEqual(st["r_median"], 1., delta=0.05)
        self.assertAlmostEqual(st["r_q84"] - st["r_q16"], 1.0, delta=0.1)   # 2 sigma_r
        self.assertAlmostEqual(st["pull_rms"], st["pull_width"])

    def test_skip_bad_fits_levels(self):
        t = tree(100)
        t["fit_status"][:10] = 3
        t["rHiErr"][10:15] *= 5.          # asymmetric errors (ratio 5)
        n = lambda skip: _bias_plot.analyze_toys(t, 1., "r", "asymmetric", skip)[0]["n_r"]
        self.assertEqual(n(0), 100)
        self.assertEqual(n(1), 95)      # the five asymmetric fits are dropped
        self.assertEqual(n(2), 85)      # and the ten failed ones

    def test_unusable_errors_stay_in_r_not_in_pull(self):
        t = tree(100)
        t["rLoErr"][:7] = 0.
        t["rHiErr"][:7] = 0.
        st, r, pull = _bias_plot.analyze_toys(t, 1., "r", "asymmetric", 0)
        self.assertEqual(st["n_r"], 100)
        self.assertEqual(st["n_bad_err"], 7)
        self.assertEqual(len(pull), 93)

    def test_error_reaching_the_range_limit_is_unusable(self):
        t = tree(50, sigma=0.5)
        t["r"][0] = 1.5
        t["rLoErr"][0] = 11.5            # r - err = -10 = r_min: the crossing was not found
        st, _, pull = _bias_plot.analyze_toys(t, 1., "r", "asymmetric", 0, -10., 10.)
        self.assertEqual(st["n_bad_err"], 1)
        st2, _, _ = _bias_plot.analyze_toys(t, 1., "r", "symmetric", 0, -10., 10.)
        self.assertEqual(st2["n_bad_err"], 0)

    def test_other_poi_branches_and_figure(self):
        t = {k.replace("r", "r_b", 1) if k.startswith("r") else k: v for k, v in tree(300).items()}
        st, r, pull = _bias_plot.analyze_toys(t, 1., "r_b")
        self.assertEqual(st["n_good"], 300)
        path = _bias_plot.plot_bias(st, r, pull, os.path.join(tmpdir(), "fig"), "bias", "r_b")
        self.assertTrue(os.path.getsize(path) > 5000)

    def test_bad_err_mode(self):
        with self.assertRaises(ValueError):
            _bias_plot.analyze_toys(tree(10), 1., "r", "nonsense")


class TestCutAndCount(unittest.TestCase):
    def test_yields_card(self):
        d, info = write_yields_card({"signal": 0.5, "signal_unc": 0.1, "backgrounds": {"dio": {"rate": 2., "unc": 0.2}, "cosmic": 0.5}},
                                    os.path.join(tmpdir(), "yc"))
        text = open(os.path.join(d, "combined.txt")).read()
        self.assertIn("process signal dio cosmic", text)
        self.assertIn("rate 0.5 2 0.5", text)
        self.assertIn("unc_dio lnN - 1.2 -", text)
        self.assertIn("unc_signal lnN 1.1 - -", text)
        self.assertNotIn("unc_cosmic", text)
        self.assertAlmostEqual(info["background"], 2.5)
        self.assertIn("observation 2.5", text)

    def test_yields_errors(self):
        from mu2estat.studies._common import StudyError
        for bad in ({"backgrounds": {"b": 1}}, {"signal": 0, "backgrounds": {"b": 1}}, {"signal": 1, "backgrounds": {"b": -1}},
                    {"signal": 1, "backgrounds": {"b": {"rate": 1, "unc": -0.1}}}):
            with self.assertRaises(StudyError):
                write_yields_card(bad, os.path.join(tmpdir(), "bad"))

    @needs_combine
    def test_yields_limits_and_significance(self):
        y = json.dumps({"signal": 0.5, "signal_unc": 0.1, "backgrounds": {"dio": {"rate": 2., "unc": 0.2}, "cosmic": 0.5}})
        r = run_task("cut_and_count", tmpdir(), work("cc_yields"), {"yields": y, "jobs": "2"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertTrue(set(TASKS["cut_and_count"].metrics) - {"limit_exp_0_shape", "limit_exp_0_shape_stat_only", "cc_to_shape_ratio",
                                                               "limit_hybrid", "limit_hybrid_err", "reference_br", "br_exp_0"} <= set(md))
        self.assertGreater(md["limit_exp_0"], md["limit_exp_0_stat_only"])        # systematics weaken the limit
        self.assertGreater(md["systematic_degradation"], 0.)
        self.assertGreater(md["significance_exp"], 0.)
        self.assertGreaterEqual(md["significance_exp_stat_only"], md["significance_exp"] * 0.99)   # systematics cannot help
        self.assertTrue(os.path.isfile(os.path.join(work("cc_yields"), "cut_and_count.png")))

    @needs_combine
    def test_data_observed_needs_observed_count(self):
        r = run_task("cut_and_count", tmpdir(), work("cc_noobs"),
                     {"yields": json.dumps({"signal": 1., "backgrounds": {"b": 3.}}), "data": "observed"})
        self.assertEqual(r["status"], "error")
        self.assertIn("observed", r["message"])

    @needs_combine
    def test_shape_model_with_counting_subdirectory(self):
        shape = model("s1")
        d = os.path.join(tmpdir(), "with_cc")
        shutil.copytree(shape, d)
        write_yields_card({"signal": 0.5, "backgrounds": {"b": 2.}}, os.path.join(d, "cc"))
        r = run_task("cut_and_count", d, work("cc_cmp"), {"compare_shape": "1", "jobs": "2"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertGreater(md["limit_exp_0_shape"], 0.)
        self.assertAlmostEqual(md["cc_to_shape_ratio"], md["limit_exp_0"] / md["limit_exp_0_shape"])
        # a shape model alone has no counting model
        nocc = run_task("cut_and_count", shape, work("cc_none"), {})
        self.assertEqual(nocc["status"], "error")
        self.assertIn("counting", nocc["message"])

    @needs_combine
    def test_toy_limit_of_a_counting_model_matches_poisson(self):
        """No background, no events: CLs = exp(-r S) so the 90% limit is -ln(0.1) / S = 2.303 for S = 1."""
        y = json.dumps({"signal": 1., "backgrounds": {"b": 0.001}, "observed": 0})
        r = run_task("cut_and_count", tmpdir(), work("cc_poisson"),
                     {"yields": y, "data": "observed", "toys": "500", "cls_acc": "0.02", "significance_too": "0", "stat_only": "0"})
        self.assertEqual(r["status"], "success", r["message"])
        self.assertAlmostEqual(r["metadata"]["limit_hybrid"], 2.303, delta=0.2)
        # the asymptotic limit (1.36) is not valid for zero events: the toys are the reason for the method
        self.assertLess(r["metadata"]["limit_exp_0"], 0.8 * r["metadata"]["limit_hybrid"])


@needs_combine
class TestHybridNew(unittest.TestCase):
    def test_adaptive_limit_near_asymptotic(self):
        asym = run_task("limits", model("s1"), work("h_asym"))["metadata"]["limit_exp_0"]
        r = run_task("hybrid_limits", model("s1"), work("h_adapt"), {"toys": "200", "cls_acc": "0.05"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertTrue(set(TASKS["hybrid_limits"].metrics) & set(md) >= {"limit_obs", "limit_obs_err", "r_max_used"})
        self.assertAlmostEqual(md["limit_obs"], asym, delta=0.3 * asym)
        self.assertAlmostEqual(md["asymptotic_limit_exp_0"], asym, delta=0.01 * asym)
        self.assertGreater(md["limit_obs_err"], 0.)

    def test_grid_mode_bands_and_core_budget(self):
        r = run_task("hybrid_limits", model("s1"), work("h_grid"), {"toys": "300", "mode": "grid", "n_points": "6", "jobs": "2"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        bands = [md[f"limit_exp_{k}"] for k in ("m2", "m1", "0", "p1", "p2")]
        self.assertEqual(bands, sorted(bands))
        self.assertAlmostEqual(md["limit_exp_0"], md["asymptotic_limit_exp_0"], delta=0.25 * md["asymptotic_limit_exp_0"])
        self.assertAlmostEqual(md["limit_obs"], md["asymptotic_limit_exp_0"], delta=0.35 * md["asymptotic_limit_exp_0"])
        self.assertEqual(len(md["grid_points"]), 6)
        self.assertTrue(os.path.isfile(md["grid_merged"]))

    def test_grid_needs_toys_and_bad_options(self):
        for params in ({"mode": "grid"}, {"lhc_mode": "bogus"}, {"test_statistic": "bogus"}):
            r = run_task("hybrid_limits", model("s1"), work("h_bad"), dict(params, r_max="10"))
            self.assertEqual(r["status"], "error", params)

    def test_significance_from_toys(self):
        a = run_task("significance", model("s1"), work("hs_asym"), {"signal_strength": "3"})["metadata"]["significance_exp"]
        r = run_task("significance", model("s1"), work("hs_toys"), {"signal_strength": "3", "method": "hybridnew", "toys": "500"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertEqual(md["method"], "hybridnew")
        self.assertAlmostEqual(md["significance_exp"], a, delta=0.6)
        self.assertGreater(md["pvalue_exp"], 0.)

    def test_registry_and_budget_parameters(self):
        self.assertEqual(check_registry(), [])
        self.assertEqual(TASKS["hybrid_limits"].param("jobs").maximum, 20)
        self.assertEqual(TASKS["hybrid_limits"].param("mode").choices, ("adaptive", "grid"))


@needs_combine
class TestBiasStudies(unittest.TestCase):
    def test_bias_test_reports_parity_statistics(self):
        r = run_task("bias_test", model("s1"), work("bias_new"), {"toys": "30", "expect_signal": "2"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        for k in ("pull_median", "pull_fit_mean", "pull_fit_width", "r_median", "r_q16", "r_q84", "n_skipped", "n_r_at_bound"):
            self.assertIn(k, md)
        self.assertLess(md["r_q16"], md["r_median"])
        self.assertLess(md["r_median"], md["r_q84"])
        self.assertTrue(os.path.isfile(os.path.join(work("bias_new"), "bias_test.png")))
        bad = run_task("bias_test", model("s1"), work("bias_bad"), {"toys": "10", "skip_bad_fits": "3"})
        self.assertEqual(bad["status"], "error")

    def test_bias_scan(self):
        r = run_task("bias_scan", model("s1"), work("bias_scan"), {"injected": "0,2", "toys": "20", "jobs": "2"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertEqual(md["n_points"], 2)
        self.assertEqual([p["injected"] for p in md["points"]], [0., 2.])
        self.assertTrue(all(p["n_good"] >= 10 for p in md["points"]))
        self.assertTrue(os.path.isfile(os.path.join(work("bias_scan"), "bias_scan.png")))
        self.assertEqual(run_task("bias_scan", model("s1"), work("bias_scan_bad"), {"injected": ""})["status"], "error")


class TestMultiPOIOptions(unittest.TestCase):
    def test_resolve_poi_and_fixed_others(self):
        info = resolve_model(model("mp", TOY2))
        self.assertEqual(list(info.pois), ["r", "r_b"])
        self.assertEqual(info.poi, "r")
        self.assertEqual(info.other_pois, ["r_b"])
        b = resolve_model(model("mp", TOY2), poi="r_b")
        self.assertEqual(b.poi, "r_b")
        self.assertEqual(b.other_pois, ["r"])
        from mu2estat.studies._common import expect_args, freeze_args, poi_sets, poi_args
        self.assertEqual(freeze_args(b), ["--freezeParameters", "r"])
        self.assertEqual(poi_sets(b, 2.), ["r=0", "r_b=2.0"])
        self.assertEqual(expect_args(b, 2.), [])
        self.assertEqual(expect_args(info, 2.), ["--expectSignal", "2.0"])
        self.assertIn("--redefineSignalPOIs", poi_args(b))
        fl = resolve_model(model("mp", TOY2), poi="r_b", other_pois="float")
        self.assertEqual(freeze_args(fl), [])
        self.assertEqual(poi_sets(fl), ["r=0"])

    def test_bad_poi_and_mode(self):
        from mu2estat.studies._common import StudyError
        with self.assertRaises(StudyError):
            resolve_model(model("mp", TOY2), poi="nope")
        with self.assertRaises(StudyError):
            resolve_model(model("mp", TOY2), other_pois="sometimes")

    def test_user_freeze_merges_with_other_pois(self):
        from mu2estat.studies._common import freeze_args
        b = resolve_model(model("mp", TOY2), poi="r_b")
        self.assertEqual(apply_extra(freeze_args(b), ["--freezeParameters", "lumi"]), ["--freezeParameters", "r,lumi"])

    @needs_combine
    def test_limits_per_poi(self):
        r = run_task("limits", model("mp", TOY2), work("mp_all"), {"all_pois": "1"})
        self.assertEqual(r["status"], "success", r["message"])
        md = r["metadata"]
        self.assertEqual(set(md["limits_by_poi"]), {"r", "r_b"})
        for poi in ("r", "r_b"):
            self.assertGreater(md[f"limit_exp_0__{poi}"], 0.)
        self.assertEqual(md["limit_exp_0"], md["limit_exp_0__r"])
        self.assertNotAlmostEqual(md["limit_exp_0__r"], md["limit_exp_0__r_b"], places=2)   # the signals differ in peak position
        one = run_task("limits", model("mp", TOY2), work("mp_b"), {"poi": "r_b"})
        self.assertEqual(one["metadata"]["poi"], "r_b")
        self.assertAlmostEqual(one["metadata"]["limit_exp_0"], md["limit_exp_0__r_b"], delta=0.02 * md["limit_exp_0__r_b"])
        # the other POI is frozen at 0 by default and profiled with other_pois=float
        log = open(os.path.join(work("mp_b"), "logs", "limits_AsymptoticLimits.log")).readline()
        self.assertIn("--redefineSignalPOIs r_b", log)
        self.assertRegex(log, r"--freezeParameters (\S*,)?r(,\S*)?( |$)")
        fl = run_task("limits", model("mp", TOY2), work("mp_float"), {"poi": "r_b", "other_pois": "float"})
        self.assertEqual(fl["status"], "success", fl["message"])
        log = open(os.path.join(work("mp_float"), "logs", "limits_AsymptoticLimits.log")).readline()
        self.assertNotRegex(log, r"--freezeParameters (\S*,)?r(,\S*)?( |$)")
        self.assertIn("r=0", log)

    @needs_combine
    def test_significance_and_bias_of_the_second_poi(self):
        r = run_task("significance", model("mp", TOY2), work("mp_sig"), {"poi": "r_b", "signal_strength": "4"})
        self.assertEqual(r["status"], "success", r["message"])
        self.assertEqual(r["metadata"]["poi"], "r_b")
        self.assertGreater(r["metadata"]["significance_exp"], 0.5)
        b = run_task("bias_test", model("mp", TOY2), work("mp_bias"), {"poi": "r_b", "toys": "24", "expect_signal": "3"})
        self.assertEqual(b["status"], "success", b["message"])
        self.assertEqual(b["metadata"]["poi"], "r_b")
        self.assertGreater(b["metadata"]["n_good"], 10)
        self.assertAlmostEqual(b["metadata"]["r_mean"], 3., delta=2.)


if __name__ == "__main__":
    unittest.main()
