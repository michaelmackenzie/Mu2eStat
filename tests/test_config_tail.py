"""config_builder /2: the `tail` block (a DIO-like tail replaced by generated spectrum x response) and its override.

Run: python -m unittest tests.test_config_tail   (in the Combine environment; see AGENTS.md)."""

import copy
import json
import math
import os
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mu2estat import config_builder as cb  # noqa: E402
from test_config_builder import EXAMPLE, SHAPES, needs_root, write_all  # noqa: E402

TAIL = {"start": 102., "truth": "trk_40/gen", "response": "trk_40/resp", "rel_error": 0.2}


def example(tail=TAIL):
    with open(EXAMPLE) as f:
        cfg = json.load(f)
    cfg["schema"] = cb.SCHEMA
    p = next(p for c in cfg["channels"] if c["name"] == "sr" for p in c["processes"] if p["sample"] == "dio")
    if tail is not None:
        p["tail"] = copy.deepcopy(tail)
    return cfg


def truth_shape(x):
    return 1000. * math.exp(-(x - 70.) / 8.)


class SchemaTests(unittest.TestCase):
    def test_valid_and_invalid_blocks(self):
        self.assertEqual(cb.validate_config(example()), [])
        for key in TAIL:
            bad = {k: v for k, v in TAIL.items() if k != key}
            self.assertIn(key, "\n".join(cb.validate_config(example(bad))), key)
        self.assertIn("rel_error", "\n".join(cb.validate_config(example(dict(TAIL, rel_error=-1.)))))
        self.assertIn("start", "\n".join(cb.validate_config(example(dict(TAIL, start="x")))))

    def test_v1_rejects_tail(self):
        cfg = example()
        cfg["schema"] = "mu2estat.config_builder/1"
        self.assertIn("tail", "\n".join(cb.validate_config(cfg)))

    def test_not_with_rate_block(self):
        cfg = example()
        next(p for c in cfg["channels"] for p in c["processes"] if p["sample"] == "dio")["rate"] = {
            "from": ["trk_50/obs"], "scale": 1.}
        self.assertIn("tail", "\n".join(cb.validate_config(cfg)))

    def test_override_and_describe(self):
        cfg = example()
        self.assertTrue(cb.parse_overrides(cfg, {"tail.sr.dio": "0"})["shape"]["tail"][("sr", "dio")] is False)
        cb.parse_overrides(cfg, {"tail.dio": "1"})
        with self.assertRaises(cb.ConfigError):
            cb.parse_overrides(cfg, {"tail.sr.dio": "maybe"})
        with self.assertRaises(cb.ConfigError):               # no tail block on the signal
            cb.parse_overrides(cfg, {"tail.sr.signal": "1"})
        with self.assertRaises(cb.ConfigError):
            cb.parse_overrides(cfg, {"tail.sr.nothing": "1"})
        d = cb.describe_config(cfg)
        self.assertIn("tail.sr.dio", [k["key"] if "key" in k else k.get("name") for k in d["knobs"]])
        v1 = example()
        v1["schema"] = "mu2estat.config_builder/1"
        v1["channels"][0]["processes"][0].pop("tail", None)
        with self.assertRaises(cb.ConfigError):
            cb.parse_overrides(v1, {"tail.sr.dio": "0"})


@needs_root
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ROOT
        cls.tmp = tempfile.mkdtemp(prefix="config_tail_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)
        f = ROOT.TFile(os.path.join(cls.dir, "ConvAna.cnv_ana.dio.root"), "UPDATE")
        f.cd("Ana/Hist/trk_40")
        g = ROOT.TH1D("gen", "", 100, 70., 120.)       # generated spectrum, falling
        for i in range(1, 101):
            g.SetBinContent(i, truth_shape(g.GetBinCenter(i)))
        g.Write()
        r = ROOT.TH1D("resp", "", 40, -2., 2.)         # response: x_reco - x_true, a Gaussian with sigma 0.4
        for i in range(1, 41):
            r.SetBinContent(i, math.exp(-0.5 * (r.GetBinCenter(i) / 0.4) ** 2))
        r.Write()
        f.Close()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def dio(self, cfg, **ov):
        model, info = cb.make_model(cfg, hist_dir=self.dir, **ov)
        h = model.channels["sr"].processes["dio"].shape.hist
        bins = [(h.GetBinLowEdge(i), h.GetBinContent(i), h.GetBinError(i)) for i in range(1, h.GetNbinsX() + 1)
                if h.GetBinLowEdge(i) > 99.9 and h.GetBinLowEdge(i) < 105.9]     # the window 100-106 of the sr channel
        return bins, info["channels"]["sr"]

    def test_tail_replaced_above_start_and_normalized(self):
        off, _ = self.dio(example(None))
        on, ch = self.dio(example())
        self.assertEqual(len(on), len(off))
        for (lo, a, _), (_, b, _) in zip(off, on):
            if lo + 0.25 < 102.:
                self.assertEqual(a, b, lo)            # unchanged below the start
        above = lambda bins: sum(c for lo, c, _ in bins if lo + 0.25 > 102.)
        self.assertAlmostEqual(above(on) / above(off), 1., places=12)
        self.assertAlmostEqual(sum(c for _, c, _ in on) / sum(c for _, c, _ in off), 1., places=12)
        # the tail follows the falling truth spectrum (smeared by 0.4 MeV/c): bin ratio ~ exp(-0.5/8)
        tail = [c for lo, c, _ in on if lo + 0.25 > 102.]
        for a, b in zip(tail, tail[1:]):
            self.assertAlmostEqual(b / a, math.exp(-0.5 / 8.), places=2)
        for lo, c, e in on:
            if lo + 0.25 > 102.:
                self.assertAlmostEqual(e / c, 0.2, places=12)
        t = ch["treatment"]["dio"]["tail"]
        self.assertEqual((t["start"], t["rel_error"], t["applied"]), (102., 0.2, True))
        self.assertNotIn("tail", ch["treatment"]["signal"])

    def test_yield_unchanged(self):
        _, a = self.dio(example(None))
        _, b = self.dio(example())
        self.assertAlmostEqual(b["yields"]["dio"] / a["yields"]["dio"], 1., places=12)

    def test_override_off_equals_no_block(self):
        off, _ = self.dio(example(None))
        ov, ch = self.dio(example(), **{"tail.sr.dio": "0"})
        self.assertEqual(off, ov)
        self.assertNotIn("tail", ch["treatment"]["dio"])
        ov, _ = self.dio(example(), **{"tail.dio": "0"})
        self.assertEqual(off, ov)

    def test_window_below_start_skips_the_tail(self):
        off, _ = self.dio(example(None), window_hi=102.)
        on, ch = self.dio(example(), window_hi=102.)
        self.assertEqual(off, on)
        self.assertFalse(ch["treatment"]["dio"]["tail"]["applied"])

    def test_shape_hists_are_not_replaced(self):
        cfg = example()
        next(p for p in cfg["channels"][0]["processes"] if p["sample"] == "dio")["shape"] = {
            "model": "template", "hists": ["trk_50/obs"]}
        bins, _ = self.dio(cfg)
        # the rate histogram has the tail, the shape source (trk_50) does not: shape fixed by the CR, rate by the SR
        self.assertTrue(all(c > 0 for _, c, _ in bins))

    def test_fit_range_beyond_window_is_an_error(self):
        cfg = example()
        next(p for p in cfg["channels"][0]["processes"] if p["sample"] == "dio")["shape"] = {
            "model": "fit", "function": "chebychev", "order": 1, "fit_range": [95., 110.]}
        with self.assertRaises(cb.ConfigError) as c:
            cb.make_model(cfg, hist_dir=self.dir)
        self.assertIn("tail", str(c.exception))

    def test_missing_histogram_is_a_clear_error(self):
        with self.assertRaises(cb.ConfigError) as c:
            cb.make_model(example(dict(TAIL, truth="trk_40/nothing")), hist_dir=self.dir)
        self.assertIn("tail", str(c.exception).lower())
        self.assertIn("channel 'sr' process 'dio'", str(c.exception))


if __name__ == "__main__":
    unittest.main()
