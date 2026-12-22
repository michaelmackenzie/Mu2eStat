"""mu2ecombine counting models: window(), window_kappas(), counting_model() on synthetic inputs.

Run: python -m unittest tests.test_counting   (in the Combine environment; see AGENTS.md)."""

import os
import shutil
import sys
import tempfile
import unittest
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mu2ecombine as mc  # noqa: E402
from mu2ecombine.hist import arrays, make  # noqa: E402
from test_mu2ecombine import scaled, toy  # noqa: E402


def values(h):
    return arrays(h)[1]


class WindowTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.sig = toy(rng.normal(105, 0.5, 20000), 2., 40, 100., 110.)
        self.bkg = toy(100 + rng.exponential(4, 20000), 60., 40, 100., 110.)

    def test_maximizes_significance(self):
        lo, hi = mc.window(self.sig, self.bkg)
        s, b = values(self.sig), values(self.bkg)
        best = max(((s[i:j].sum() / np.sqrt(s[i:j].sum() + b[i:j].sum()), i, j) for i in range(40) for j in range(i + 1, 41)
                    if s[i:j].sum() > 0 and b[i:j].sum() > 0))
        self.assertEqual((lo, hi), (100 + 0.25 * best[1], 100 + 0.25 * best[2]))
        self.assertTrue(lo < 105 < hi and hi - lo < 4)

    def test_full_range_and_errors(self):
        self.assertEqual(mc.window(self.sig, self.bkg, optimize=False), (100., 110.))
        other = toy(np.linspace(100, 110, 100), 1., 20, 100., 110.)
        with self.assertRaises(mc.ModelError):
            mc.window(self.sig, other)

    def test_no_signal_gives_the_full_range(self):
        empty = make(np.linspace(100, 110, 41), np.zeros(40), None, "empty")
        self.assertEqual(mc.window(empty, self.bkg), (100., 110.))


class CountingModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.sig = toy(rng.normal(105, 0.4, 20000), 2., 40, 100., 110.)
        cls.bkg = toy(100 + rng.exponential(4, 20000), 50., 40, 100., 110.)
        cls.cr = toy(100 + rng.exponential(4, 20000), 30., 40, 100., 110.)
        cls.tmp = tempfile.mkdtemp(prefix="m2c_counting_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def model(self, name, fit_signal=False):
        model = mc.Model(name, poi_range=(0, 20))
        sr = model.channel("sr", mc.observable(f"p_{name}_sr", 100, 110, bin_width=0.25))
        sr.add("signal", mc.Fit("gauss", self.sig) if fit_signal else self.sig, signal=True)
        sr.add("bkg", mc.Template(self.bkg, variations={"bshape": (scaled(self.bkg, 1.3), scaled(self.bkg, 0.8))}))
        cr = model.channel("cr", mc.observable(f"p_{name}_cr", 100, 110, bin_width=0.25))
        cr.add("bkg", self.cr)
        model.lnN("lumi", 1.1, processes="bkg")
        model.shape_shift("pscale", shift=0.1, processes="signal", channels="sr")
        model.rate_param("k_bkg", "bkg", init=1., range=(0, 5))
        model.rate_param("yieldScale", "*", range=(0, 100), frozen=True)
        model.mc_stats(enabled=True)
        model.group("rate", ["lumi"])
        model.header = ["R_mue used for signal: 1.000e-15"]
        return model

    def test_windows_and_yields(self):
        model = self.model("w1")
        results = model.build()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cc, windows = mc.counting_model(model, results)
        self.assertEqual(sorted(windows), ["cr", "sr"])
        self.assertEqual(windows["cr"], (100., 110.))               # a channel without a signal: the full range
        lo, hi = windows["sr"]
        self.assertTrue(lo < 105 < hi < 110)
        edges = results["sr"].channel.edges
        i, j = int(np.searchsorted(edges, lo - 1e-9)), int(np.searchsorted(edges, hi - 1e-9))
        built = cc.build()
        for p in ("signal", "bkg"):
            self.assertAlmostEqual(built["sr"].card_rates[p], results["sr"].expected[p][i:j].sum(), places=9)
        self.assertAlmostEqual(built["cr"].card_rates["bkg"], results["cr"].expected["bkg"].sum(), places=9)
        self.assertEqual(len(built["sr"].channel.edges), 2)
        self.assertEqual(cc.name, "w1_cc")

    def test_kappas_are_window_yield_ratios(self):
        model = self.model("w2")
        results = model.build()
        r = results["sr"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cc, windows = mc.counting_model(model, results, windows={"sr": (103., 106.)})
        self.assertEqual(windows["sr"], (103., 106.))
        k = mc.window_kappas(r, "bkg", 103., 106.)
        up, down = values(r.templates["bkg_bshapeUp"]), values(r.templates["bkg_bshapeDown"])
        nominal = values(r.templates["bkg"])
        i, j = 12, 24
        self.assertAlmostEqual(k["bshape"][0], up[i:j].sum() / nominal[i:j].sum(), places=9)
        self.assertAlmostEqual(k["bshape"][1], down[i:j].sum() / nominal[i:j].sum(), places=9)
        self.assertAlmostEqual(k["bshape"][0], 1.3, places=6)
        ks = mc.window_kappas(r, "signal", 103., 106.)
        self.assertIn("pscale", ks)
        out = os.path.join(self.tmp, "w2")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cc.write(out, shapes=False)
        card = open(os.path.join(out, "combined.txt")).read()
        self.assertNotIn("shapes ", card)
        self.assertIn("bshape lnN", card)
        self.assertIn("pscale lnN", card)
        self.assertIn(f"{k['bshape'][1]:.4f}/{k['bshape'][0]:.4f}", card)

    def test_fitted_pdf_kappas(self):
        model = self.model("w3", fit_signal=True)
        results = model.build()
        k = mc.window_kappas(results["sr"], "signal", 104., 106.)
        self.assertIn("pscale", k)
        up, down = k["pscale"]
        self.assertTrue(up > 0 and down > 0 and abs(up - 1) > 1e-3 and abs(down - 1) > 1e-3)
        # moving the peak either way takes events out of a window centred on it
        self.assertTrue(up < 1 and down < 1)

    def test_model_terms_are_copied(self):
        model = self.model("w4")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cc, _ = mc.counting_model(model)
        out = os.path.join(self.tmp, "w4")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cc.write(out, shapes=False)
        card = open(os.path.join(out, "combined.txt")).read()
        self.assertIn("lumi lnN", card)
        self.assertIn("k_bkg rateParam", card)
        self.assertIn("nuisance edit freeze yieldScale", card)
        self.assertIn("mcstat_sr_bkg lnN", card)
        self.assertIn("rate group = lumi", card)
        self.assertIn("R_mue used for signal", card)
        self.assertNotIn("autoMCStats", card)

    def test_window_specifications(self):
        model = self.model("w5")
        results = model.build()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, full = mc.counting_model(model, results, windows="full")
            _, mixed = mc.counting_model(model, results, windows={"sr": (102.1, 107.9), "cr": "optimize"})
            _, opt = mc.counting_model(model, results)
        self.assertEqual(full, {"sr": (100., 110.), "cr": (100., 110.)})
        self.assertEqual(mixed["sr"], (102., 108.))                 # moved to the nearest bin edges
        self.assertEqual(mixed["cr"], (100., 110.))                 # nothing to optimize without a signal
        self.assertNotEqual(opt["sr"], (100., 110.))
        for bad in ("best", (105, 105), (3, 4), ("a",)):
            with self.assertRaises(mc.ModelError, msg=bad):
                mc.counting_model(model, results, windows={"sr": bad})

    def test_mc_uncertainty_from_inputs(self):
        model = self.model("w6")
        results = model.build()
        sr_in = {"signal": self.sig, "bkg": self.bkg}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cc, windows = mc.counting_model(model, results, windows={"sr": (103., 106.)}, inputs={"sr": sr_in})
        built = cc.build()["sr"]
        _, v, var = arrays(self.bkg)
        want = np.sqrt(var[12:24].sum()) / v[12:24].sum()
        self.assertAlmostEqual(built.mc_rel["bkg"], want, places=9)
        self.assertEqual(built.mc_rel.get("signal", 0.) > 0, True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cc0, _ = mc.counting_model(model, results, windows={"sr": (103., 106.)}, inputs={})
        self.assertFalse(cc0.build()["sr"].mc_rel.get("bkg"))        # a process without a histogram has no MC error

    def test_two_dimensional_channels_are_refused(self):
        model = mc.Model("w7")
        ch = model.channel("xy", (mc.observable("w7x", 0, 2, bins=2), mc.observable("w7y", 0, 2, bins=2)))
        h = ROOT_TH2()
        ch.add("signal", h, signal=True)
        with self.assertRaises(mc.ModelError):
            mc.counting_model(model)


def ROOT_TH2():
    import ROOT
    h = ROOT.TH2D("w7h", "", 2, 0, 2, 2, 0, 2)
    h.SetDirectory(0)
    h.Fill(0.5, 0.5, 1.)
    return h


if __name__ == "__main__":
    unittest.main()
