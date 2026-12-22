"""config_builder /2: per-process shape treatments, shapes and rates from control regions, shape overrides.

Run: python -m unittest tests.test_config_shapes   (in the Combine environment; see AGENTS.md)."""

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
from test_config_builder import (EXAMPLE, NGEN, NORM, SHAPES, integral, needs_root, write_all,  # noqa: E402
                                 write_file)


def example():
    with open(EXAMPLE) as f:
        cfg = json.load(f)
    cfg["schema"] = cb.SCHEMA
    return cfg


def process(cfg, channel, sample):
    ch = next(c for c in cfg["channels"] if c["name"] == channel)
    return next(p for p in ch["processes"] if p["sample"] == sample)


def with_shape(shape, channel="sr", sample="dio", **extra):
    cfg = example()
    p = process(cfg, channel, sample)
    p["shape"] = shape
    p.update(extra)
    return cfg


def problems(cfg, schema=None):
    if schema:
        cfg["schema"] = schema
    return "\n".join(cb.validate_config(cfg))


class SchemaTests(unittest.TestCase):
    def test_v1_rejects_shape_and_rate(self):
        p = problems(with_shape({"model": "uniform"}), schema="mu2estat.config_builder/1")
        self.assertIn("requires schema", p)
        p = problems(with_shape({"model": "uniform"}, rate={"from": ["trk_50/obs"], "scale": 1.}),
                     schema="mu2estat.config_builder/1")
        self.assertIn("rate", p)

    def test_valid_shapes(self):
        for shape in ({"model": "template", "hists": ["trk_50/obs"]},
                      {"model": "fit", "function": "chebychev", "order": 2, "hists": ["trk_40/obs", "trk_50/obs"],
                       "combine": "unit"},
                      {"model": "fit", "function": "exp_poly", "order": 1, "fit_range": [95, 110],
                       "sparse_fallback": {"min_filled_fraction": 0.5, "model": "uniform"}},
                      {"model": "uniform"}):
            self.assertEqual(cb.validate_config(with_shape(shape)), [], shape)

    def test_shape_errors(self):
        self.assertIn("function", problems(with_shape({"model": "fit", "function": "nonsense"})))
        self.assertIn("combine", problems(with_shape({"model": "template", "hists": ["trk_40/obs", "trk_50/obs"]})))
        self.assertIn("weights", problems(with_shape({"model": "template", "hists": ["trk_40/obs", "trk_50/obs"],
                                                      "combine": "weights", "weights": [1.]})))
        self.assertIn("weights", problems(with_shape({"model": "template", "hists": ["trk_40/obs"],
                                                      "combine": "sum", "weights": [1.]})))
        self.assertIn("model", problems(with_shape({"model": "spline"})))

    def test_rate_errors(self):
        both = {"from": ["trk_50/obs"], "scale": 1., "scale_from": {"numerator": "a", "denominator": "b"}}
        self.assertIn("scale", problems(with_shape({"model": "uniform"}, rate=both)))
        self.assertIn("scale", problems(with_shape({"model": "uniform"}, rate={"from": ["trk_50/obs"]})))
        self.assertIn("rate_fallback", problems(with_shape({"model": "uniform"}, rate={"from": ["x"], "scale": 1.},
                                                           rate_fallback={"hists": ["x"], "divide_by": 2.})))
        self.assertIn("divide_by", problems(with_shape({"model": "uniform"}, rate_fallback={"hists": ["x"],
                                                                                              "divide_by": 0.})))

    def test_shape_overrides_are_validated(self):
        cfg = with_shape({"model": "fit", "function": "chebychev", "order": 1},
                         rate={"from": ["trk_50/obs"], "scale": 1.})
        cb.parse_overrides(cfg, {"function.sr.dio": "exp_poly", "order.sr.dio": "2", "fit_range_lo.sr.dio": "98",
                                 "shape_hists.dio": "trk_50/obs", "shape_combine.sr.dio": "unit",
                                 "rate_scale.sr.dio": "0.5", "binned": "0", "prior.momentum_scale": "off"})
        for key, value, message in (("function.sr.dio", "nonsense", "function"),
                                    ("order.sr.dio", "0.5", "order"),
                                    ("shape_combine.sr.dio", "median", "combine"),
                                    ("rate_scale.sr.dio", "-1", "scale"),
                                    ("prior.momentum_scale", "maybe", "prior")):
            with self.assertRaises(cb.ConfigError, msg=key) as c:
                cb.parse_overrides(cfg, {key: value})
            self.assertIn(message, str(c.exception), key)
        with self.assertRaises(cb.ConfigError):      # unknown process in a shape override
            cb.parse_overrides(cfg, {"function.sr.nothing": "uniform"})
        v1 = example()
        v1["schema"] = "mu2estat.config_builder/1"
        with self.assertRaises(cb.ConfigError):
            cb.parse_overrides(v1, {"function.sr.dio": "uniform"})

    def test_describe_config_lists_shape_knobs(self):
        d = cb.describe_config(with_shape({"model": "fit", "function": "chebychev", "order": 1}))
        text = json.dumps(d)
        for knob in ("function.sr.dio", "order.sr.dio", "fit_range_lo.sr.dio", "shape_hists.sr.dio",
                     "prior.momentum_scale", "binned"):
            self.assertIn(knob, text)


@needs_root
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="config_shapes_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)
        cls.clean_files()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    @classmethod
    def clean_files(cls):
        """Extra samples: `sparse` (a few filled bins in set 40), `narrow` (set 40 only in the window),
        `empty` (nothing in set 40; set 50 has the cosmics-like control region)."""
        norm = dict(NORM, ngen=NGEN, ngen_ok=1, live_ok=0, livetime=0.)
        write_file(os.path.join(cls.dir, "ConvAna.cnv_ana.sparse.root"),
                   lambda x: 4. if 101.2 < x < 101.8 else 0., norm)
        write_file(os.path.join(cls.dir, "ConvAna.cnv_ana.narrow.root"),
                   lambda x: 3. if 100. <= x < 106. else 0., norm)
        write_file(os.path.join(cls.dir, "ConvAna.cnv_ana.empty.root"),
                   lambda x: 2., norm)
        import ROOT
        f = ROOT.TFile(os.path.join(cls.dir, "ConvAna.cnv_ana.empty.root"), "UPDATE")
        for n in ("obs",):
            h = f.Get("Ana/Hist/trk_40/" + n)
            h.Reset()
            f.cd("Ana/Hist/trk_40")
            h.Write("", ROOT.TObject.kOverwrite)
        f.Close()

    def cfg(self, shape=None, sample="dio", channel="sr", **extra):
        cfg = example()
        for name in [s for s in ("sparse", "narrow", "empty") if s == sample]:
            cfg["samples"].append({"name": name, "title": name, "files": [f"ConvAna.cnv_ana.{name}.root"],
                                   "normalization": {"method": "ngen", "npot": 1e18, "rate": 1e-3}})
        ch = next(c for c in cfg["channels"] if c["name"] == channel)
        if sample not in [p["sample"] for p in ch["processes"]]:
            ch["processes"].append({"sample": sample})
        p = process(cfg, channel, sample)
        if shape is not None:
            p["shape"] = shape
        p.update(extra)
        return cfg

    def build(self, cfg, **ov):
        model, info = cb.make_model(cfg, hist_dir=self.dir, **ov)
        return model, info, info["channels"][ov.get("_ch", "sr")]

    def treatment(self, cfg, sample="dio", channel="sr", **ov):
        model, info = cb.make_model(cfg, hist_dir=self.dir, **ov)
        ch = info["channels"][channel]
        return ch["treatment"][sample], ch["yields"][sample], model, info

    def weight(self, sample):
        return {"dio": 1e18 * 3e-3 / NGEN, "narrow": 1e18 * 1e-3 / NGEN, "sparse": 1e18 * 1e-3 / NGEN,
                "empty": 1e18 * 1e-3 / NGEN}[sample]

    # --- shape from a control region, rate from the SR ----------------------------------------------------------

    def test_template_shape_from_control_region_keeps_sr_rate(self):
        t, y, _, _ = self.treatment(self.cfg({"model": "template", "hists": ["trk_50/obs"]}))
        self.assertAlmostEqual(y / (self.weight("dio") * integral(SHAPES["dio"], 100., 106.)), 1., places=9)
        self.assertEqual(t["shape_hists"], ["trk_50/obs"])
        self.assertEqual(t["model"], "template")

    def test_fit_shape_from_control_region_keeps_sr_rate(self):
        t, y, _, _ = self.treatment(self.cfg({"model": "fit", "function": "chebychev", "order": 1,
                                              "hists": ["trk_50/obs"], "binned": True}))
        self.assertAlmostEqual(y / (self.weight("dio") * integral(SHAPES["dio"], 100., 106.)), 1., places=9)
        self.assertEqual(t["model"], "fit")
        self.assertEqual(t["function"], "chebychev")

    def test_unit_and_sum_combine(self):
        two = ["trk_40/obs", "trk_50/obs"]
        base = self.weight("dio") * integral(SHAPES["dio"], 100., 106.)
        for combine in ("unit", "sum"):
            t, y, _, _ = self.treatment(self.cfg({"model": "template", "hists": two, "combine": combine}))
            self.assertAlmostEqual(y / base, 1., places=9, msg=combine)
            self.assertEqual(t["combine"], combine)
        t, y, _, _ = self.treatment(self.cfg({"model": "fit", "function": "chebychev", "order": 1, "hists": two,
                                              "combine": "weights", "weights": [1., 0.2]}))
        self.assertEqual(t["weights"], [1., 0.2])
        self.assertAlmostEqual(y / base, 1., places=9)

    def test_control_region_with_other_binning_is_rebinned(self):
        """A control-region histogram with finer bins (0.25 vs 0.5) than the channel is rebinned; with a bin edge not on the
        window grid it is an error."""
        import ROOT
        path = os.path.join(self.dir, "ConvAna.cnv_ana.dio.root")
        f = ROOT.TFile(path, "UPDATE")
        f.mkdir("Ana/Hist/crfine")
        f.cd("Ana/Hist/crfine")
        h = ROOT.TH1D("obs", "", 400, 70., 120.)
        h.Sumw2()
        for i in range(1, 401):
            h.SetBinContent(i, 1.)
            h.SetBinError(i, 1.)
        h.Write()
        odd = ROOT.TH1D("odd", "", 50, 70.1, 120.1)
        odd.Sumw2()
        for i in range(1, 51):
            odd.SetBinContent(i, 1.)
            odd.SetBinError(i, 1.)
        odd.Write()
        f.Close()
        t, y, _, _ = self.treatment(self.cfg({"model": "template", "hists": ["crfine/obs"]}))
        self.assertAlmostEqual(y / (self.weight("dio") * integral(SHAPES["dio"], 100., 106.)), 1., places=9)
        with self.assertRaises(cb.ConfigError) as c:
            cb.make_model(self.cfg({"model": "template", "hists": ["crfine/odd"]}), hist_dir=self.dir)
        self.assertIn("rebin", str(c.exception))

    def test_unit_combine_with_empty_histogram_is_an_error(self):
        cfg = self.cfg({"model": "template", "hists": ["trk_40/obs"], "combine": "unit"}, sample="empty")
        with self.assertRaises(cb.ConfigError) as c:
            cb.make_model(cfg, hist_dir=self.dir, empty_process="error")
        self.assertIn("empty", str(c.exception))
        _, info = cb.make_model(cfg, hist_dir=self.dir)         # the default drops it with a record (test_config_empty)
        self.assertEqual([d["process"] for d in info["empty_processes"]], ["empty"])

    # --- rate from a control region -------------------------------------------------------------------------

    def test_rate_from_control_region_with_scale(self):
        rate = {"from": ["trk_50/obs"], "scale": 0.5}
        t, y, model, _ = self.treatment(self.cfg({"model": "template", "hists": ["trk_50/obs"]}, rate=rate))
        want = self.weight("dio") * integral(SHAPES["dio"], 100., 106., 3.) * 0.5
        self.assertAlmostEqual(y / want, 1., places=9)
        self.assertAlmostEqual(t["rate"]["cr_integral"] / (self.weight("dio") * integral(SHAPES["dio"], 100., 106., 3.)),
                               1., places=9)
        self.assertEqual(t["rate"]["scale"], 0.5)
        self.assertAlmostEqual(t["rate"]["rel_error"], t["rate"]["cr_error"] / t["rate"]["cr_integral"], places=12)

    def test_rate_from_control_region_with_transfer_factor(self):
        """scale_from measures the SR/CR ratio on looser histograms; here set 40 / set 50 = 1/3 exactly."""
        rate = {"from": ["trk_50/obs"], "scale_from": {"numerator": "trk_40/obs", "denominator": "trk_50/obs",
                                                       "lnN": "dio_tf"}}
        t, y, model, _ = self.treatment(self.cfg({"model": "template", "hists": ["trk_50/obs"]}, rate=rate))
        sr = self.weight("dio") * integral(SHAPES["dio"], 100., 106.)
        self.assertAlmostEqual(y / sr, 1., places=9)
        self.assertAlmostEqual(t["rate"]["scale_from"]["scale"], 1. / 3., places=12)
        self.assertGreater(t["rate"]["scale_from"]["rel_error"], 0.)
        self.assertIn("dio_tf", [n.name for n in model.nuisances])
        # without a named lnN the factor's uncertainty goes into the process' MC uncertainty instead
        rate["scale_from"].pop("lnN")
        t2, y2, model2, _ = self.treatment(self.cfg({"model": "template", "hists": ["trk_50/obs"]}, rate=rate))
        self.assertNotIn("dio_tf", [n.name for n in model2.nuisances])
        self.assertGreater(t2["rate"]["rel_error"], t["rate"]["rel_error"])

    def test_rate_overrides(self):
        cfg = self.cfg({"model": "template", "hists": ["trk_50/obs"]}, rate={"from": ["trk_50/obs"], "scale": 0.5})
        t, y, _, _ = self.treatment(cfg, **{"rate_scale.sr.dio": "1"})
        self.assertAlmostEqual(y / (self.weight("dio") * integral(SHAPES["dio"], 100., 106., 3.)), 1., places=9)
        t, y, _, _ = self.treatment(cfg, **{"rate_from.sr.dio": "0"})
        self.assertAlmostEqual(y / (self.weight("dio") * integral(SHAPES["dio"], 100., 106.)), 1., places=9)
        self.assertNotIn("rate", t)

    def test_rate_fallback_only_without_sr_events(self):
        fb = {"hists": ["trk_50/obs"], "divide_by": 4.}
        # the SR has events: the process histogram sets the rate
        t, y, _, _ = self.treatment(self.cfg(None, sample="narrow", rate_fallback=fb), sample="narrow")
        self.assertAlmostEqual(y / (self.weight("narrow") * integral(lambda x: 3., 100., 106.)), 1., places=9)
        self.assertFalse(t["rate"]["fallback_taken"])
        # none: the rate is the control-region integral over divide_by
        t, y, _, _ = self.treatment(self.cfg(None, sample="empty", rate_fallback=fb), sample="empty")
        want = self.weight("empty") * integral(lambda x: 2., 100., 106., 3.) / 4.
        self.assertAlmostEqual(y / want, 1., places=9)
        self.assertTrue(t["rate"]["fallback_taken"])

    # --- fit shapes ---------------------------------------------------------------------------------------

    def test_fit_range_beyond_window_needs_shape_entries_there(self):
        fit = {"model": "fit", "function": "exp_poly", "order": 1, "fit_range": [95., 110.]}
        t, _, _, _ = self.treatment(self.cfg(fit, sample="dio"))
        self.assertEqual(t["fit_range"], [95., 110.])
        with self.assertRaises(cb.ConfigError) as c:       # `narrow` has entries only in the window: no silent fallback
            cb.make_model(self.cfg(fit, sample="narrow"), hist_dir=self.dir, empty_process="error")
        self.assertIn("fit range", str(c.exception))
        t, _, _, info = self.treatment(self.cfg(fit, sample="narrow"), sample="narrow")      # drop: narrowed, with a record
        self.assertEqual(t["fit_range"], [100., 106.])
        self.assertEqual(info["narrowed_fit_ranges"][0]["process"], "narrow")

    def test_sparse_fallback(self):
        fit = {"model": "fit", "function": "chebychev", "order": 2,
               "sparse_fallback": {"min_filled_fraction": 0.75, "model": "uniform"}}
        t, _, _, _ = self.treatment(self.cfg(fit, sample="sparse"), sample="sparse")
        self.assertTrue(t["sparse"]["fallback_taken"])
        self.assertEqual(t["model"], "uniform")
        fit["sparse_fallback"]["min_filled_fraction"] = 0.05
        t, _, _, _ = self.treatment(self.cfg(fit, sample="sparse"), sample="sparse")
        self.assertFalse(t["sparse"]["fallback_taken"])
        self.assertEqual(t["model"], "fit")

    def test_overrides_change_the_applied_treatment(self):
        cfg = self.cfg({"model": "fit", "function": "chebychev", "order": 1})
        t, _, _, _ = self.treatment(cfg, **{"function.sr.dio": "exp_poly", "order.sr.dio": "2",
                                            "fit_range_lo.sr.dio": "96", "fit_range_hi.sr.dio": "108"})
        self.assertEqual((t["function"], t["order"], t["fit_range"]), ("exp_poly", 2, [96., 108.]))
        t, _, _, _ = self.treatment(cfg, **{"shape.sr.dio": "uniform"})
        self.assertEqual(t["model"], "uniform")
        t, _, _, _ = self.treatment(cfg, **{"binned": "0"})
        self.assertFalse(t["binned"])

    def test_prior_off_drops_a_variation(self):
        var = [{"name": "dio_shape", "up": "sys_40/obs_1", "down": "sys_40/obs_2", "mode": "shape_only"}]
        cfg = self.cfg({"model": "template"}, variations=var)
        t, _, _, _ = self.treatment(cfg)
        self.assertEqual(t["variations"], ["dio_shape"])
        t, _, _, _ = self.treatment(cfg, **{"prior.dio_shape": "off"})
        self.assertEqual(t["variations"], [])


if __name__ == "__main__":
    unittest.main()
