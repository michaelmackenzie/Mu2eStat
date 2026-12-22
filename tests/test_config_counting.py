"""config_builder /2: the `counting` block (cut-and-count model next to the shape model) and the counting / counting_window
overrides.

Run: python -m unittest tests.test_config_counting   (in the Combine environment; see AGENTS.md)."""

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mu2estat import config_builder as cb  # noqa: E402
from test_config_builder import needs_root, write_all  # noqa: E402
from test_config_envelope import example as env_example  # noqa: E402


def example(counting=True, **extra):
    cfg = env_example(envelope=False)
    cfg["samples"] = [s for s in cfg["samples"] if not s.get("data")]
    cfg["scale_params"] = {"processes": "*", "range": [0., 100.], "frozen": True}
    if counting:
        cfg["counting"] = dict({"window": "optimize"}, **extra)
    return cfg


def problems(cfg):
    return "\n".join(cb.validate_config(cfg))


class SchemaTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(cb.validate_config(example()), [])
        for extra in ({"window": "full"}, {"window": [102, 104]}, {"window": {"sr": [102, 104], "cr": "full"}},
                      {"dir": "counting"}, {"enabled": False}, {"drop_rate_params": ["dio_norm"]},
                      {"lnN": [{"name": "cosmics_norm", "kappa": 1.5, "processes": "cosmics"}]}):
            self.assertEqual(cb.validate_config(example(**extra)), [], extra)
        cfg = example()
        cfg["counting"] = {}
        self.assertEqual(cb.validate_config(cfg), [])

    def test_problems(self):
        for extra, word in (({"window": "best"}, "'optimize' or 'full'"), ({"window": [104, 102]}, "lo < hi"),
                            ({"window": {"nowhere": "full"}}, "unknown channel"), ({"window": {}}, "expected"),
                            ({"window": 5}, "expected"), ({"dir": "shapes"}, "clash"), ({"dir": "a b"}, "letters"),
                            ({"enabled": 1}, "true or false"), ({"drop_rate_params": ["nope"]}, "unknown rate parameter"),
                            ({"lnN": {}}, "list"), ({"lnN": [{"name": "x", "processes": "cosmics"}]}, "kappa"),
                            ({"lnN": [{"name": "x", "kappa": 1.2, "processes": "nothing"}]}, "matches nothing"),
                            ({"lnN": [{"name": "x", "kappa": 1.2, "processes": "dio"}] * 2}, "duplicate"),
                            ({"unknown": 1}, "unknown key")):
            self.assertIn(word, problems(example(**extra)), extra)

    def test_scale_parameters_may_be_dropped(self):
        self.assertEqual(cb.validate_config(example(drop_rate_params=["yieldScale", "scale_dio"])), [])

    def test_v1_rejects_the_block(self):
        cfg = example()
        cfg["schema"] = cb.SCHEMA_V1
        self.assertIn("requires schema", problems(cfg))

    def test_overrides(self):
        cfg = example()
        ov = cb.parse_overrides(cfg, {"counting": "0", "counting_window": "full", "counting_window.sr": "102,104"})
        self.assertEqual((ov["counting"], ov["counting_window"]), (False, {None: "full", "sr": [102., 104.]}))
        self.assertEqual(cb.parse_overrides(cfg, {"counting_window.cr": "optimize"})["counting_window"], {"cr": "optimize"})
        self.assertIsNone(cb.parse_overrides(cfg, {})["counting"])
        self.assertEqual(cb.parse_overrides(example(counting=False), {"counting": "1"})["counting"], True)
        for bad in ({"counting": "maybe"}, {"counting.sr": "1"}, {"counting_window": "narrow"}, {"counting_window": "104,102"},
                    {"counting_window": "1,2,3"}, {"counting_window.nowhere": "full"}):
            with self.assertRaises(cb.ConfigError, msg=bad):
                cb.parse_overrides(cfg, bad)
        v1 = example(counting=False)
        v1["schema"] = cb.SCHEMA_V1
        for key in ("counting", "counting_window"):
            with self.assertRaises(cb.ConfigError, msg=key):
                cb.parse_overrides(v1, {key: "1"})

    def test_describe(self):
        d = cb.describe_config(example())
        keys = {k["key"]: k for k in d["knobs"]}
        for key in ("counting", "counting_window", "counting_window.sr", "counting_window.cr"):
            self.assertIn(key, keys)
        self.assertEqual((keys["counting"]["value"], keys["counting"]["type"]), (True, "bool"))
        self.assertEqual(d["uncertainties"]["counting"], {"window": "optimize"})
        keys = {k["key"]: k for k in cb.describe_config(example(counting=False))["knobs"]}
        self.assertFalse(keys["counting"]["value"])
        self.assertTrue(cb.validate_report(example(counting=False), {"counting": "1", "counting_window.sr": "102,104"})["ok"])

    def test_exported_examples(self):
        for name in ("mumem_75", "mumep_40", "mumep_40_rmcfree", "mumep_40_env"):
            with open(os.path.join(ROOT_DIR, "examples", "run1a", f"{name}.json")) as f:
                cfg = json.load(f)
            self.assertEqual(cb.validate_config(cfg), [], name)
            self.assertEqual(cfg["counting"]["window"], "optimize", name)
            self.assertTrue(cb.validate_report(cfg, {"counting": "0"})["ok"])
        self.assertEqual(cfg["counting"].get("drop_rate_params"), None)
        with open(os.path.join(ROOT_DIR, "examples", "run1a", "mumep_40_rmcfree.json")) as f:
            cc = json.load(f)["counting"]
        self.assertEqual(cc["drop_rate_params"], ["rmcNorm"])
        self.assertEqual(sorted(x["name"] for x in cc["lnN"]), ["lumi", "rmcN"])


@needs_root
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="config_counting_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def build(self, name, cfg=None, **ov):
        out = os.path.join(self.tmp, name)
        cb.build(out, config=cfg or example(), hist_dir=self.dir, plots=0, **ov)
        with open(os.path.join(out, "config_builder.json")) as f:
            return out, json.load(f)

    def test_counting_model_is_written(self):
        out, info = self.build("default")
        cc = os.path.join(out, "cc")
        for f in ("combined.txt", "sr.txt", "cr.txt", "model.json", "commands.sh"):
            self.assertTrue(os.path.isfile(os.path.join(cc, f)), f)
        self.assertFalse(os.path.exists(os.path.join(cc, "shapes")))
        card = open(os.path.join(cc, "combined.txt")).read()
        self.assertNotIn("shapes ", card)
        for word in ("signal_scale_syst lnN", "momentum_scale lnN", "cosmics_norm lnN", "dio_norm rateParam",
                     "nuisance edit freeze yieldScale", "# Window (sr): "):
            self.assertIn(word, card)
        lo, hi = info["counting"]["windows"]["sr"]
        self.assertEqual(info["counting"]["windows"]["cr"], [80., 95.])           # no signal: the full range
        self.assertTrue(100. <= lo < hi <= 106.)
        self.assertIn(f"# Window (sr): {lo:.2f} - {hi:.2f}\n", card)       # the title "p [MeV/c]" names no unit
        # the yields are the shape model's in the window
        with open(os.path.join(out, "model.json")) as f:
            shape = json.load(f)["channels"]["sr"]["processes"]
        with open(os.path.join(cc, "model.json")) as f:
            count = json.load(f)["channels"]["sr"]["processes"]
        self.assertLess(sum(p["rate"] for p in count.values()), sum(p["rate"] for p in shape.values()) + 1e-9)
        self.assertEqual(info["counting"]["channels"]["sr"]["signal"], count["signal"]["rate"])

    def test_off_by_default_and_overrides(self):
        out, info = self.build("off", example(counting=False))
        self.assertFalse(os.path.exists(os.path.join(out, "cc")))
        self.assertNotIn("counting", info)
        out, info = self.build("on", example(counting=False), counting=1)
        self.assertTrue(os.path.isfile(os.path.join(out, "cc", "combined.txt")))
        out, info = self.build("zero", counting=0)
        self.assertFalse(os.path.exists(os.path.join(out, "cc")))

    def test_window_overrides(self):
        _, info = self.build("w_ov", **{"counting_window.sr": "102.5,104"})
        self.assertEqual(info["counting"]["windows"]["sr"], [102.5, 104.])
        _, info = self.build("w_full", counting_window="full")
        self.assertEqual(info["counting"]["windows"], {"sr": [100., 106.], "cr": [80., 95.]})
        _, info = self.build("w_cfg", example(window={"sr": [101, 105]}))
        self.assertEqual(info["counting"]["windows"]["sr"], [101., 105.])
        out, info = self.build("dir", example(dir="counting"))
        self.assertTrue(os.path.isfile(os.path.join(out, "counting", "combined.txt")))

    def test_kappa_equals_shape_model_window_ratio(self):
        model, info = cb.make_model(example(window={"sr": [102, 104]}), hist_dir=self.dir)
        results = model.build()
        r = results["sr"]
        import mu2ecombine as mc
        import numpy as np
        k = mc.window_kappas(r, "signal", 102., 104.)
        edges = r.channel.edges
        i, j = int(np.searchsorted(edges, 102. - 1e-9)), int(np.searchsorted(edges, 104. - 1e-9))
        up = mc.hist.arrays(r.templates["signal_signal_scale_systUp"])[1][i:j].sum()
        nominal = mc.hist.arrays(r.templates["signal"])[1][i:j].sum()
        self.assertAlmostEqual(k["signal_scale_syst"][0], up / nominal, places=9)
        cc, windows = cb.make_counting_model(model, results)
        self.assertEqual(windows["sr"], (102., 104.))
        built = cc.build()
        self.assertAlmostEqual(built["sr"].card_rates["signal"], r.expected["signal"][i:j].sum(), places=9)

    def test_drop_rate_params_and_replacing_lnN(self):
        cfg = example(drop_rate_params=["dio_norm"],
                      lnN=[{"name": "cosmics_norm", "kappa": 2.0, "processes": "cosmics"},
                           {"name": "extra_cc", "kappa": 1.2, "processes": "dio", "channels": "sr"}])
        out, _ = self.build("drop", cfg)
        card = open(os.path.join(out, "cc", "combined.txt")).read()
        self.assertNotIn("dio_norm", card)
        self.assertIn("extra_cc lnN", card)
        self.assertIn("2.0000", card)
        self.assertNotIn("1.3000", card)                         # the shape model's cosmics_norm (1.3) is replaced
        shape_card = open(os.path.join(out, "combined.txt")).read()
        self.assertIn("dio_norm rateParam", shape_card)
        self.assertIn("1.3000", shape_card)
        self.assertNotIn("extra_cc", shape_card)

    def test_shape_model_is_unchanged_by_counting(self):
        out, _ = self.build("same_a")
        ref, _ = self.build("same_b", counting=0)
        for f in ("combined.txt", "sr.txt", "cr.txt"):
            a = open(os.path.join(out, f)).read().replace(os.path.basename(out), "X")
            b = open(os.path.join(ref, f)).read().replace(os.path.basename(ref), "X")
            self.assertEqual(a, b, f)


if __name__ == "__main__":
    unittest.main()
