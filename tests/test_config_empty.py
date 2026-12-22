"""config_builder: processes that are empty after cuts (empty_process = drop | error).

Run: python -m unittest tests.test_config_empty   (in the Combine environment; see AGENTS.md)."""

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
from test_config_builder import NGEN, NORM, SHAPES, needs_root, write_all, write_file  # noqa: E402


def example():
    with open(os.path.join(ROOT_DIR, "examples", "config_builder_example.json")) as f:
        cfg = json.load(f)
    cfg["schema"] = cb.SCHEMA
    return cfg


def reset(path, *hists):
    """Empty the named histograms (relative to Ana/Hist) of a test file."""
    import ROOT
    f = ROOT.TFile(path, "UPDATE")
    for name in hists:
        h = f.Get("Ana/Hist/" + name)
        h.Reset()
        f.cd("Ana/Hist/" + os.path.dirname(name))
        h.Write("", ROOT.TObject.kOverwrite)
    f.Close()


@needs_root
class EmptyProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="config_empty_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)
        norm = dict(NORM, ngen=NGEN, ngen_ok=1, live_ok=0, livetime=0.)
        # every histogram of these is empty after the cuts
        write_file(os.path.join(cls.dir, "ConvAna.cnv_ana.rpc0.root"), SHAPES["rpc"], norm)
        reset(os.path.join(cls.dir, "ConvAna.cnv_ana.rpc0.root"), "trk_40/obs", "trk_50/obs")
        write_file(os.path.join(cls.dir, "ConvAna.cnv_ana.signal0.root"), SHAPES["signal"], norm)
        reset(os.path.join(cls.dir, "ConvAna.cnv_ana.signal0.root"), "trk_40/obs", "trk_50/obs")
        # filled in the window, but its control-region histogram (the shape source) is empty
        write_file(os.path.join(cls.dir, "ConvAna.cnv_ana.nocr.root"), lambda x: 2., norm)
        reset(os.path.join(cls.dir, "ConvAna.cnv_ana.nocr.root"), "trk_50/obs")
        # entries only inside the window: nothing below it for a fit range that reaches 95
        write_file(os.path.join(cls.dir, "ConvAna.cnv_ana.narrow.root"), lambda x: 3. if 100. <= x < 106. else 0., norm)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cfg(self, rpc=True, **kw):
        """The example config; `rpc` reads the empty file (`rpc0`); extra samples for the tests."""
        cfg = example()
        for s in cfg["samples"]:
            if s["name"] == "rpc":
                s["files"] = ["ConvAna.cnv_ana.rpc0.root"]
                s["enabled"] = rpc
        cfg.update(kw)
        return cfg

    def add(self, cfg, sample, **extra):
        """A process of the extra sample (the file ConvAna.cnv_ana.<sample>.root) in the sr channel."""
        cfg["samples"].append({"name": sample, "title": sample, "files": [f"ConvAna.cnv_ana.{sample}.root"],
                               "normalization": {"method": "ngen", "npot": 1e18, "rate": 1e-3}})
        sr = next(c for c in cfg["channels"] if c["name"] == "sr")
        sr["processes"].append(dict(sample=sample, **extra))

    def build(self, cfg, **ov):
        out = tempfile.mkdtemp(dir=self.tmp)
        cb.build(os.path.join(out, "model"), config=cfg, hist_dir=self.dir, plots="0", **ov)
        with open(os.path.join(out, "model", "config_builder.json")) as f:
            info = json.load(f)
        with open(os.path.join(out, "model", "combined.txt")) as f:
            card = f.read()
        return info, card

    # --- drop (default) -------------------------------------------------------------------------------------------

    def test_empty_histogram_is_dropped_with_a_record(self):
        info, card = self.build(self.cfg())
        d = [x for x in info["dropped_processes"] if x["process"] == "rpc"]
        self.assertEqual([(x["channel"], x["process"]) for x in d], [("sr", "rpc")])
        self.assertIn("yield", d[0]["reason"])
        self.assertNotIn("rpc", info["channels"]["sr"]["yields"])
        self.assertIn("signal", info["channels"]["sr"]["yields"])
        self.assertIn("dio", card)
        self.assertNotIn("rpc", [w for line in card.splitlines() if line.startswith("process") for w in line.split()])

    def test_nuisances_of_a_dropped_process_are_removed(self):
        """rpc_norm is attached to the rpc process only: no lnN line and no dangling reference in the card."""
        info, card = self.build(self.cfg())
        self.assertNotIn("rpc_norm", card)
        self.assertIn("cosmics_norm", card)          # the others stay

    def test_empty_fit_range_is_dropped(self):
        cfg = self.cfg()
        self.add(cfg, "nocr", shape={"model": "fit", "function": "chebychev", "order": 1, "hists": ["trk_50/obs"]})
        info, _ = self.build(cfg)
        d = [x for x in info["dropped_processes"] if x["process"] == "nocr"]
        self.assertEqual(len(d), 1)
        self.assertIn("fit range", d[0]["reason"])
        self.assertNotIn("nocr", info["channels"]["sr"]["yields"])

    def test_no_entries_beyond_the_window_narrows_the_fit_to_the_window(self):
        cfg = self.cfg()
        self.add(cfg, "narrow", shape={"model": "fit", "function": "exp_poly", "order": 1, "fit_range": [95., 110.]})
        info, _ = self.build(cfg)
        n = [x for x in info["narrowed_fit_ranges"] if x["process"] == "narrow"]
        self.assertEqual(len(n), 1)
        self.assertEqual(n[0]["fit_range"], [100., 106.])
        self.assertEqual(info["channels"]["sr"]["treatment"]["narrow"]["fit_range"], [100., 106.])

    def test_nothing_empty_changes_nothing(self):
        info, _ = self.build(example())
        self.assertNotIn("dropped_processes", info)
        self.assertEqual(info["empty_processes"], [])
        self.assertEqual(info["narrowed_fit_ranges"], [])

    # --- the signal and the error mode ---------------------------------------------------------------------------

    def test_empty_signal_is_always_an_error(self):
        for mode in ("drop", "error"):
            cfg = self.cfg(rpc=False)
            self.add(cfg, "signal0")
            for s in cfg["samples"]:
                s["signal"] = s["name"] == "signal0"
            cfg["uncertainties"]["lnN"] = [x for x in cfg["uncertainties"]["lnN"] if x["name"] != "signal_eff"]
            cfg["uncertainties"]["shape_shift"] = []
            for ch in cfg["channels"]:
                ch["processes"] = [p for p in ch["processes"] if p["sample"] != "signal"]
            cfg["samples"] = [x for x in cfg["samples"] if x["name"] != "signal"]
            with self.assertRaises(cb.ConfigError) as c:
                cb.make_model(cfg, hist_dir=self.dir, empty_process=mode)
            self.assertIn("signal", str(c.exception), mode)
            self.assertIn("'sr'", str(c.exception))

    def test_error_mode_names_channel_and_process(self):
        with self.assertRaises(cb.ConfigError) as c:
            cb.make_model(self.cfg(), hist_dir=self.dir, empty_process="error")
        self.assertIn("channel 'sr' process 'rpc'", str(c.exception))
        self.assertIn("empty", str(c.exception))
        cfg = self.cfg(empty_process="error")            # the config key does the same
        with self.assertRaises(cb.ConfigError):
            cb.make_model(cfg, hist_dir=self.dir)
        # the override wins over the config
        cb.make_model(cfg, hist_dir=self.dir, empty_process="drop")

    def test_error_mode_fit_range_cases(self):
        cfg = self.cfg(empty_process="error")
        sr = next(c for c in cfg["channels"] if c["name"] == "sr")
        sr["processes"] = [p for p in sr["processes"] if p["sample"] != "rpc"]
        cfg["uncertainties"]["lnN"] = [x for x in cfg["uncertainties"]["lnN"] if x["name"] != "rpc_norm"]
        cfg["samples"] = [x for x in cfg["samples"] if x["name"] != "rpc"]
        self.add(cfg, "narrow", shape={"model": "fit", "function": "exp_poly", "order": 1, "fit_range": [95., 110.]})
        with self.assertRaises(cb.ConfigError) as c:
            cb.make_model(cfg, hist_dir=self.dir)
        self.assertIn("beyond the window", str(c.exception))
        self.assertIn("'narrow'", str(c.exception))

    def test_validation_of_the_option(self):
        self.assertIn("empty_process", "\n".join(cb.validate_config(self.cfg(empty_process="ignore"))))
        self.assertEqual(cb.validate_config(self.cfg(empty_process="drop")), [])
        with self.assertRaises(cb.ConfigError):
            cb.parse_overrides(self.cfg(), {"empty_process": "keep"})
        self.assertEqual(cb.parse_overrides(self.cfg(), {"empty_process": "error"})["empty_process"], "error")
        self.assertIn("empty_process", [k["key"] for k in cb.describe_config(self.cfg())["knobs"]])

    def test_a_channel_with_only_the_signal_builds(self):
        cfg = self.cfg()
        cfg["channels"] = [c for c in cfg["channels"] if c["name"] == "sr"]
        sr = cfg["channels"][0]
        sr["processes"] = [{"sample": "signal"}, {"sample": "rpc"}]
        cfg["samples"] = [x for x in cfg["samples"] if x["name"] in ("signal", "rpc")]
        cfg["uncertainties"]["lnN"] = [x for x in cfg["uncertainties"]["lnN"] if x["name"] in ("rpc_norm", "signal_eff")]
        cfg["uncertainties"]["shape_shift"] = []
        cfg["rate_params"] = []
        info, card = self.build(cfg)
        self.assertEqual([x["process"] for x in info["dropped_processes"]], ["rpc"])
        self.assertIn("signal", card)


if __name__ == "__main__":
    unittest.main()
