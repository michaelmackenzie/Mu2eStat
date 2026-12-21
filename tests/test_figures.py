"""Model figures, the automatic yieldScale, dropped processes and the fit_diagnostics task.

Run: python -m unittest tests.test_figures   (in the Combine environment; see AGENTS.md)."""

import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "tests"))

from test_config_builder import EXAMPLE, HAVE_COMBINE, needs_combine, needs_root, write_all  # noqa: E402

from mu2estat import cli, config_builder as cb  # noqa: E402
from mu2estat.tasks import check_registry, run_task  # noqa: E402

TOY = os.path.join(ROOT_DIR, "examples", "toy_builder.py")


@needs_root
class FigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="figures_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)
        cls.params = dict(config=EXAMPLE, hist_dir=cls.dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_figures_by_default_and_listed(self):
        res = cli.do_build("mu2estat.config_builder", dict(self.params, **{"scale.cosmics": 1}), os.path.join(self.tmp, "on"))
        self.assertEqual(res["status"], "success", res["message"])
        figs = res["metadata"]["figures"]
        names = {os.path.basename(f) for f in figs}
        for ch in ("sr", "cr"):
            for n in (f"{ch}_overview.png", f"{ch}_overview_log.png", f"{ch}_prefit.png"):
                self.assertIn(n, names)
        for f in figs:
            self.assertTrue(os.path.isfile(f) and f in res["files"])
        info = json.load(open(os.path.join(self.tmp, "on", "config_builder.json")))
        self.assertTrue(info["plots"])
        self.assertNotIn("figure_warnings", info)

    def test_plots_off(self):
        res = cli.do_build("mu2estat.config_builder", dict(self.params, plots=0), os.path.join(self.tmp, "off"))
        self.assertEqual(res["status"], "success", res["message"])
        self.assertNotIn("figures", res["metadata"])
        self.assertFalse(os.path.isdir(os.path.join(self.tmp, "off", "figures")))

    def test_plots_knob_and_validation(self):
        knobs = {k["key"]: k for k in cb.describe_config(EXAMPLE)["knobs"]}
        self.assertEqual(knobs["plots"]["type"], "bool")
        self.assertEqual(cb.validate_report(EXAMPLE, {"plots": "0"})["problems"], [])
        self.assertTrue(cb.validate_report(EXAMPLE, {"plots": "maybe"})["problems"])

    def test_merge_factor(self):
        self.assertEqual(cb._merge_factor(200), 1)
        self.assertEqual(cb._merge_factor(600), 6)
        self.assertLessEqual(601 // cb._merge_factor(601), 100 + 1)

    def test_auto_yield_scale_and_dropped(self):
        out = os.path.join(self.tmp, "ys")
        res = cli.do_build("mu2estat.config_builder", dict(self.params, plots=0, **{"scale.cosmics": 0}), out)
        self.assertEqual(res["status"], "success", res["message"])
        card = open(os.path.join(out, "combined.txt")).read()
        self.assertRegex(card, r"yieldScale\s+rateParam\s+sr\s+signal")
        dropped = {(d["channel"], d["process"]) for d in res["metadata"]["dropped_processes"]}
        self.assertEqual(dropped, {("sr", "cosmics"), ("cr", "cosmics")})
        self.assertIn("dropped_processes", json.load(open(os.path.join(out, "config_builder.json"))))

    def test_declared_yield_scale_is_kept(self):
        cfg = json.load(open(EXAMPLE))
        cfg["rate_params"].append({"name": "yieldScale", "processes": "*", "init": 1.0, "range": [0.0, 5.0]})
        path = os.path.join(self.tmp, "cfg_ys.json")
        json.dump(cfg, open(path, "w"))
        out = os.path.join(self.tmp, "ys2")
        cb.build(out, config=path, hist_dir=self.dir, plots=0)
        lines = [l for l in open(os.path.join(out, "combined.txt")) if l.startswith("yieldScale")]
        self.assertTrue(lines)
        self.assertTrue(all("[0,5]" in l for l in lines), lines)

    @needs_combine
    def test_yield_scale_does_not_change_limits(self):
        auto = os.path.join(self.tmp, "ys_auto")
        cb.build(auto, config=EXAMPLE, hist_dir=self.dir, plots=0)
        old = os.path.join(self.tmp, "ys_old")
        shutil.copytree(auto, old)
        card = os.path.join(old, "combined.txt")
        lines = [l for l in open(card) if not l.startswith(("yieldScale", "nuisance edit freeze yieldScale"))]
        open(card, "w").writelines(lines)
        a = run_task("limits", auto, os.path.join(self.tmp, "wa"), {})
        b = run_task("limits", old, os.path.join(self.tmp, "wb"), {})
        self.assertEqual(a["status"], "success", a["message"])
        self.assertIsNotNone(a["metadata"]["limit_obs"])
        self.assertEqual(a["metadata"]["limit_obs"], b["metadata"]["limit_obs"])


@needs_combine
class FitDiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="fitdiag_test_")
        res = cli.do_build(TOY, ["control_region=1"], os.path.join(cls.tmp, "model"))
        cls.model = res["metadata"]["model_dir"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_registry(self):
        self.assertEqual(check_registry(), [])

    def test_fit_diagnostics(self):
        res = run_task("fit_diagnostics", self.model, os.path.join(self.tmp, "fd"), {"signal_strength": 1})
        self.assertEqual(res["status"], "success", res["message"])
        m = res["metadata"]
        self.assertAlmostEqual(m["r_fit"], 1., delta=0.05)
        self.assertEqual(m["fit_status"], 0)
        self.assertGreater(m["n_nuisances"], 0)
        self.assertNotIn("figure_warnings", m)
        names = {os.path.basename(f) for f in m["figures"]}
        for n in ("nuisance_pulls.png", "sr_fit_s.png", "sr_prefit.png", "cr_fit_s.png"):
            self.assertIn(n, names)
        for f in m["figures"]:
            self.assertTrue(os.path.isfile(f) and f in res["files"])


if __name__ == "__main__":
    unittest.main()
