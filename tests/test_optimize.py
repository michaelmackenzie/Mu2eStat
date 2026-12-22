"""mu2estat.optimize (cut optimizer), its numpy core and the optimize_selection task on synthetic Mu2eEvtAna files.

Run: python -m unittest tests.test_optimize   (in the Combine environment; see AGENTS.md)."""

import glob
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

import numpy as np

try:
    import awkward as ak
    import ROOT       # noqa: F401
    import uproot
    HAVE = True
except ImportError:
    HAVE = False
HAVE_COMBINE = shutil.which("combine") is not None and shutil.which("text2workspace.py") is not None

if HAVE:
    import optimize_toy as T
    from mu2estat import _optcore as core
    from mu2estat import optimize as op
    from mu2estat import tasks
    try:
        op.selection_config()
        HAVE_SC = True
    except op.OptimizeError:
        HAVE_SC = False
else:
    HAVE_SC = False

needs = unittest.skipUnless(HAVE, "needs ROOT, uproot and awkward")
needs_sc = unittest.skipUnless(HAVE_SC, "needs a Mu2eEvtAna clone (MU2EEVTANA_DIR) with the tree-alias table")
needs_combine = unittest.skipUnless(HAVE and HAVE_SC and HAVE_COMBINE, "needs a Combine environment")


def LD(*a, **k):
    """load_dataset with no fixed preselection unless asked (the toy files have no trigger/charge branches)."""
    k.setdefault("preselection", "none")
    return op.load_dataset(*a, **k)


def random_events(seed, n=300, complex_bkg=False):
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 4, n)
    x = np.round(rng.uniform(-30., 130., counts.sum()), 0 if seed % 2 else 3)   # some values sit exactly on edges
    ev = np.repeat(np.arange(n), counts)
    is_sig = rng.random(n) < 0.4
    ws = np.where(is_sig, rng.uniform(0.5, 1.5, n), 0.)
    wb = np.where(~is_sig, rng.uniform(0.5, 1.5, n), 0.)
    if complex_bkg:
        wb = wb + 1j * np.where(~is_sig, rng.uniform(0., 1., n), 0.)
    e = core.Events(w_sig=ws, w_bkg=wb, event_numbers=np.arange(n))
    e.arrays["dts"] = (ev, x)
    return e


@needs
class WindowTables(unittest.TestCase):
    def check(self, complex_bkg, seed):
        e = random_events(seed, complex_bkg=complex_bkg)
        var = core.CutVar("dts", 0., 100., cut_type=core.VWIN, step=10.)
        mask = np.random.default_rng(seed + 1).random(e.size) < 0.8
        S, B, s_all, b_all = core.window_tables(var, e, mask)
        edges = core.window_edges(var)
        ev, x = e.arrays["dts"]
        for i in range(len(edges)):
            for j in range(i + 1, len(edges)):
                hit = np.zeros(e.size, bool)
                hit[ev[(x >= edges[i]) & (x <= edges[j])]] = True
                ok = mask & ~hit
                self.assertAlmostEqual(S[i, j], e.w_sig[ok].sum(), places=9, msg=(i, j))
                self.assertAlmostEqual(B[i, j], e.w_bkg[ok].sum(), places=9, msg=(i, j))
        self.assertAlmostEqual(s_all, e.w_sig[mask].sum())

    def test_equals_brute_force(self):
        for seed in (1, 2, 3, 4):
            self.check(False, seed)

    def test_complex_background(self):
        self.check(True, 5)

    def test_passes_events_is_the_same_cut(self):
        e = random_events(7)
        var = core.CutVar("dts", 0., 100., cut_type=core.VWIN, step=10., applied=True)
        var.cut_lo, var.cut_hi = 20., 50.
        ev, x = e.arrays["dts"]
        hit = np.zeros(e.size, bool)
        hit[ev[(x >= 20.) & (x <= 50.)]] = True
        np.testing.assert_array_equal(core.passes_events(var, e), ~hit)

    def test_split_keeps_arrays(self):
        e = random_events(8)
        tr, te = e.split()
        for part, parity in ((tr, 0), (te, 1)):
            self.assertTrue(np.all(part.event_numbers % 2 == parity))
            ev, x = part.arrays["dts"]
            self.assertTrue(ev.max() < part.size)
            # every value belongs to an event of this half: counts match the original
            orig_ev, orig_x = e.arrays["dts"]
            keep = e.event_numbers[orig_ev] % 2 == parity
            np.testing.assert_array_equal(np.sort(x), np.sort(orig_x[keep]))
        self.assertAlmostEqual(tr.w_sig.sum() + te.w_sig.sum(), 2 * e.w_sig.sum())

    def test_best_window_is_brute_force_best(self):
        e = random_events(9)
        var = core.CutVar("dts", 0., 100., cut_type=core.VWIN, step=10.)
        cuts = [var]
        fom = core.s_over_sqrt_b
        n0 = core.evaluate_yields(cuts, e)
        tp = core._find_window_point(0, cuts, e, n0[0], n0[1], 1.0, fom, loosen=True)
        S, B, _, _ = core.window_tables(var, e, np.ones(e.size, bool))
        best = max(fom(S[i, j], B[i, j]) for i in range(11) for j in range(i + 1, 11))
        best = max(best, fom(*n0))
        if tp is None or tp.remove:           # no window at all is the best
            self.assertAlmostEqual(fom(*n0), best)
        else:
            self.assertAlmostEqual(fom(tp.n_sig, tp.n_bkg), best, places=9)


@needs
class FiguresOfMerit(unittest.TestCase):
    def test_hand_computation(self):
        s, b = 7., 11.
        self.assertAlmostEqual(core.s_over_sqrt_b(s, b), 7. / math.sqrt(11.))
        self.assertAlmostEqual(core.asimov_z(s, b), math.sqrt(2 * ((s + b) * math.log(1 + s / b) - s)))
        self.assertAlmostEqual(core.punzi_fom(s, b), 7. / (0.64 + math.sqrt(11.)))
        self.assertAlmostEqual(core.inv_expected_limit(s, b), s / core.expected_ul_events(b))
        # the expected 90% CL upper limit with no background is 2.3 events (Poisson, CLs)
        self.assertAlmostEqual(core.expected_ul_events(0.), 2.302585, places=3)
        self.assertEqual(core.s_over_sqrt_b(1., 0.), 0.)

    def test_names(self):
        self.assertEqual(sorted(op.FOMS), sorted(core.FOM_FUNCTIONS))
        with self.assertRaises(op.OptimizeError):
            op.make_fom("nonsense")

    def test_sideband_uncertainty(self):
        f = op.make_fom("s_over_sqrt_b", sideband_extrap=1.8)
        b, n = 4., 100.
        rel = 1.8 / math.sqrt(n)
        self.assertAlmostEqual(f(10., complex(b, n)), 10. / math.sqrt(b * (1 + rel * rel * b)))
        # under one sideband event counts as one
        self.assertAlmostEqual(f(10., complex(b, 0.2)), 10. / math.sqrt(b * (1 + 1.8 ** 2 * b)))


class ToyBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAVE:
            raise unittest.SkipTest("needs ROOT, uproot and awkward")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.hist, cls.sig, cls.bkg = T.make_inputs(cls.tmp.name)
        cls.cfg = os.path.join(cls.tmp.name, "cfg.json")
        with open(cls.cfg, "w") as f:
            json.dump(T.toy_config(cls.hist), f)

    @classmethod
    def tearDownClass(cls):
        if HAVE:
            cls.tmp.cleanup()

    VARS = [{"var": "trk.trkqual", "type": "lower", "range": [0., 1.]},
            {"var": "trk.upstream_dts", "type": "veto_window", "range": [-100., 400.], "step": 5.},
            {"var": "trk.t0", "type": "lower", "range": [300., 1600.]}]


@needs_sc
class Toy(ToyBase):
    def test_known_optimum(self):
        specs = op.parse_variables(self.VARS)
        ds = LD(self.cfg, specs)
        res = op.optimize(ds, top_n=3)
        best = res["candidates"][0]
        cuts = {c["name"]: c for c in best["cuts"]}
        # signal quality is flat above 0.4; the background has no events with a lower value
        self.assertAlmostEqual(cuts["trk.trkqual"]["lo"], 0.4, delta=0.03)
        # the partners of the background lie in [55, 100], the signal's far away (>= 150): the window covers the first
        w = cuts["trk.upstream_dts"]
        self.assertLessEqual(w["lo"], 55.)
        self.assertGreaterEqual(w["hi"], 100.)
        self.assertLess(w["hi"], 150.)
        self.assertGreater(best["eff"], 0.97)
        self.assertGreater(best["fom_full"], 2. * res["baseline"]["fom"])
        self.assertEqual(res["rank_by"], "fom_test")
        # ranked by the test FoM
        foms = [c["fom_test"] for c in res["candidates"]]
        self.assertEqual(foms, sorted(foms, reverse=True))

    def test_window_and_normalization(self):
        specs = op.parse_variables(self.VARS[:1])
        ds = LD(self.cfg, specs)
        sig = self.sig
        in_win = (sig["trk_p"] >= 102.) & (sig["trk_p"] <= 107.)
        w = ds.info["normalization"]["signal"]
        scale = 1e18 * 1e-15 / T.N_GEN
        self.assertAlmostEqual(float(ds.events.w_sig.sum()), in_win.sum() * scale, delta=1e-9 * scale * in_win.sum())
        self.assertEqual(ds.info["window"], [102., 107.])
        ds2 = LD(self.cfg, specs, window=[103., 106.])
        self.assertLess(ds2.events.size, ds.events.size)

    def test_split_and_fom_on_both_halves(self):
        specs = op.parse_variables(self.VARS)
        ds = LD(self.cfg, specs)
        res = op.optimize(ds, top_n=1)
        c = res["candidates"][0]
        cuts = op.make_cuts(specs)
        for cv, d in zip(cuts, specs):
            for k in c["cuts"]:
                if k["name"] == d.label:
                    cv.applied = True
                    cv.cut_lo = k.get("lo", cv.cut_lo)
                    cv.cut_hi = k.get("hi", cv.cut_hi)
        ev = ds.events
        even = ev.event_numbers % 2 == 0
        mask = core.pass_mask(cuts, ev)
        s_tr = 2 * ev.w_sig[mask & even].sum()
        b_tr = 2 * ev.w_bkg[mask & even].sum()
        s_te = 2 * ev.w_sig[mask & ~even].sum()
        b_te = 2 * ev.w_bkg[mask & ~even].sum()
        self.assertAlmostEqual(c["fom_train"], s_tr / math.sqrt(b_tr), places=9)
        self.assertAlmostEqual(c["fom_test"], s_te / math.sqrt(b_te), places=9)
        self.assertAlmostEqual(c["s"], ev.w_sig[mask].sum())
        self.assertAlmostEqual(c["b"], ev.w_bkg[mask].sum())
        self.assertAlmostEqual(sum(v for n, v in c["yields"].items() if n == "signal"), c["s"])
        # no split: train == test
        res2 = op.optimize(ds, split=False, top_n=1)
        c2 = res2["candidates"][0]
        self.assertAlmostEqual(c2["fom_train"], c2["fom_test"])
        self.assertEqual(res2["rank_by"], "fom_train")

    def test_json_selection_roundtrip(self):
        # an expression variable (no tree alias) still gets a valid JSON cut
        specs = op.parse_variables(self.VARS + [{"var": "trk.n_st_inter", "expr": "trk_nst_down + trk_nst_up",
                                                 "type": "discrete", "range": [0, 3]}])
        res = op.optimize(LD(self.cfg, specs), top_n=2)
        doc = op.selection_json(res["candidates"], 9500, name_prefix="t")
        self.assertEqual([s["id"] for s in doc["sets"]], [9500, 9501])
        op.selection_config().loads(json.dumps(doc))
        self.assertTrue(all(s["hists"] == ["trk", "trs"] for s in doc["sets"]))
        # the JSON set selects the same signal-region events and weights as the optimizer's mask (alias variables only)
        # drop the expression variable from this comparison: re-run without it
        res = op.optimize(LD(self.cfg, op.parse_variables(self.VARS)), top_n=2)
        doc = op.selection_json(res["candidates"], 9500)
        scale = 1e18 / T.N_GEN
        for k, c in enumerate(res["candidates"]):
            tot = {}
            for name, ev, rate in (("signal", self.sig, 1e-15), ("dio", self.bkg, 1e-8)):
                arrays = {"trk_qual": np.asarray(ev["trk_qual"], np.float64), "trk_t0": np.asarray(ev["trk_t0"], np.float64),
                          "trk_upstream_dts": ev["trk_upstream_dts"]}
                m = op.selection_mask(doc, 9500 + k, arrays)
                p = np.asarray(ev["trk_p"], np.float64)
                tot[name] = float((m & (p >= 102.) & (p <= 107.)).sum()) * scale * rate
            self.assertAlmostEqual(tot["signal"], c["s"], delta=1e-9 * abs(c["s"]) + 1e-30)
            self.assertAlmostEqual(tot["dio"], c["b"], delta=1e-9 * abs(c["b"]) + 1e-30)

    def test_cpp_strings(self):
        specs = op.parse_variables(self.VARS)
        ds = LD(self.cfg, specs)
        c = op.optimize(ds, top_n=1)["candidates"][0]
        self.assertIn("Sum(trk_upstream_dts >= ", c["cpp"])
        self.assertIn("trk_qual > ", c["cpp"])
        # the C++ string evaluated with numpy (translated) selects the same events as the mask
        ev = self.bkg
        cut = {k["name"]: k for k in c["cuts"]}
        q, t0 = np.asarray(ev["trk_qual"], np.float64), np.asarray(ev["trk_t0"], np.float64)
        w = cut["trk.upstream_dts"]
        dts = ev["trk_upstream_dts"]
        veto = ~np.asarray(ak.any((dts >= w["lo"]) & (dts <= w["hi"]), axis=1))
        m = (q > cut["trk.trkqual"]["lo"]) & veto & (t0 > cut["trk.t0"]["lo"]) if "trk.t0" in cut else (q > cut["trk.trkqual"]["lo"]) & veto
        p = np.asarray(ev["trk_p"], np.float64)
        scale = 1e18 / T.N_GEN * 1e-8
        self.assertAlmostEqual(float((m & (p >= 102.) & (p <= 107.)).sum()) * scale, c["b"], delta=1e-9 * c["b"])

    def test_condition_or(self):
        decl = [{"var": "trk.pid", "type": "lower", "range": [-1., 1.],
                 "condition": {"var": "trk.cluster_e", "le": 0., "mode": "or"}}]
        specs = op.parse_variables(decl)
        ds = LD(self.cfg, specs)
        cuts = op.make_cuts(specs)
        cuts[0].applied, cuts[0].cut_lo = True, 0.5
        mask = core.pass_mask(cuts, ds.events)
        # events with trk_cluster <= 0 pass whatever their pid
        sig = self.sig
        p = np.asarray(sig["trk_p"], np.float64)
        in_win = (p >= 102.) & (p <= 107.)
        exp = in_win & ((np.asarray(sig["trk_cluster"]) <= 0.) | (np.asarray(sig["trk_pid"]) > 0.5))
        n_sig = int((mask & (ds.sample == 0)).sum())
        self.assertEqual(n_sig, int(exp.sum()))
        c = {"var": "trk.pid", "cut_type": core.LEFT, "lo": 0.5, "branch": "trk_pid",
             "condition": {"var": "trk.cluster_e", "branch": "trk_cluster", "le": 0., "mode": "or"}}
        self.assertEqual(op.cut_leaf(c), {"any": [{"var": "trk.cluster_e", "le": 0.}, {"var": "trk.pid", "gt": 0.5}]})
        self.assertEqual(op.cut_cpp(c), "(((trk_cluster <= 0.0) || (trk_pid > 0.5)))")

    def test_scalar_veto_json(self):
        c = {"var": "trk.upstream_dt", "branch": "trk_upstream_dt", "cut_type": core.VETO, "lo": 40., "hi": 110.}
        self.assertEqual(op.cut_leaf(c), {"any": [{"var": "trk.upstream_dt", "max": 40.}, {"var": "trk.upstream_dt", "gt": 110.}]})

    def test_flat_samples_and_sidebands(self):
        specs = op.parse_variables(self.VARS[:1])
        ds = LD(self.cfg, specs, window=[103., 106.], flat_samples=["dio"], flat_window=[100., 110.])
        p = np.asarray(self.bkg["trk_p"], np.float64)
        n_flat = ((p >= 100.) & (p <= 110.)).sum()
        scale = 1e18 / T.N_GEN * 1e-8 * 3. / 10.
        self.assertAlmostEqual(float(np.real(ds.events.w_bkg).sum()), n_flat * scale, delta=1e-9 * n_flat * scale)
        ds = LD(self.cfg, specs, window=[103., 106.], sidebands=[[100., 103.], [106., 110.]], sideband_extrap=1.8)
        self.assertTrue(np.iscomplexobj(ds.events.w_bkg))
        n_side = (((p >= 100.) & (p < 103.)) | ((p > 106.) & (p <= 110.))).sum()
        self.assertAlmostEqual(float(np.imag(ds.events.w_bkg).sum()), n_side * 1e18 / T.N_GEN * 1e-8, delta=1e-6 * n_side * 1e10)
        res = op.optimize(ds, sideband_extrap=1.8, top_n=1)
        self.assertGreater(res["candidates"][0]["fom_full"], 0.)
        with self.assertRaises(op.OptimizeError):
            LD(self.cfg, specs, sidebands=[[100., 103.]])           # no default extrapolation factor
        with self.assertRaises(op.OptimizeError):
            LD(self.cfg, specs, flat_samples=["dio"])               # needs flat_window

    def test_random_grid(self):
        specs = op.parse_variables(self.VARS)
        ds = LD(self.cfg, specs)
        res = op.optimize(ds, n_grid=300, top_n=1)
        self.assertTrue(0 < len(res["grid"]) <= 300)
        self.assertTrue(all(0. <= g["eff"] <= 1. for g in res["grid"]))


@needs_sc
class Errors(ToyBase):
    def test_unmapped_branch(self):
        with self.assertRaises(op.OptimizeError) as cm:
            op.parse_variables([{"branch": "trk_crv_x", "type": "lower", "range": [0, 1]}])
        self.assertIn("no JSON selection variable", str(cm.exception))
        with self.assertRaises(op.OptimizeError):
            op.parse_variables([{"var": "evt.apr", "type": "lower", "range": [0, 1]}])      # no branch of the same quantity
        with self.assertRaises(op.OptimizeError):
            op.parse_variables([{"var": "no.such", "type": "lower", "range": [0, 1]}])

    def test_bad_declarations(self):
        bad = [{"var": "trk.p", "type": "wobble", "range": [0, 1]},
               {"var": "trk.p", "type": "lower", "range": [1, 0]},
               {"var": "trk.p", "type": "lower"},
               {"var": "trk.upstream_dts", "type": "lower", "range": [0, 1]},                  # array needs a window
               {"var": "trk.upstream_dts", "type": "veto_window", "range": [0, 100]},          # step missing
               {"var": "trk.upstream_dts", "type": "veto_window", "range": [0, 100], "step": 30.},   # not a divisor
               {"var": "trk.p", "type": "both", "range": [0, 1], "condition": {"var": "trk.t0", "le": 1, "mode": "maybe"}},
               {"var": "trk.p", "type": "lower", "range": [0, 1], "extra": 1}]
        for d in bad:
            with self.assertRaises(op.OptimizeError, msg=str(d)):
                op.parse_variables([d])
        with self.assertRaises(op.OptimizeError):
            op.parse_variables([])
        with self.assertRaises(op.OptimizeError):                                               # the same variable twice
            op.parse_variables([self.VARS[0], self.VARS[0]])

    def test_missing_branch_in_tree(self):
        with tempfile.TemporaryDirectory() as d:
            hist, _, _ = T.make_inputs(d, n_sig=500, n_bkg=500, drop=("trk_upstream_dts",))
            cfg = os.path.join(d, "c.json")
            with open(cfg, "w") as f:
                json.dump(T.toy_config(hist), f)
            specs = op.parse_variables(self.VARS[:2])
            with self.assertRaises(op.OptimizeError) as cm:
                LD(cfg, specs)
            self.assertIn("trk_upstream_dts", str(cm.exception))
            # a scalar-only declaration works on the same files
            LD(cfg, op.parse_variables(self.VARS[:1]))

    def test_missing_normalization(self):
        with tempfile.TemporaryDirectory() as d:
            hist, _, _ = T.make_inputs(d, n_sig=300, n_bkg=300, norm=False)
            cfg = os.path.join(d, "c.json")
            with open(cfg, "w") as f:
                json.dump(T.toy_config(hist), f)
            with self.assertRaises(op.OptimizeError) as cm:
                LD(cfg, op.parse_variables(self.VARS[:1]))
            self.assertIn("Nothing is estimated", str(cm.exception))

    def test_no_signal_sample(self):
        cfg = T.toy_config(self.hist)
        cfg["samples"][0]["signal"] = False
        path = os.path.join(self.tmp.name, "nosig.json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        with self.assertRaises(op.OptimizeError):
            LD(path, op.parse_variables(self.VARS[:1]))

    def test_unknown_samples_and_set(self):
        specs = op.parse_variables(self.VARS[:1])
        with self.assertRaises(op.OptimizeError):
            LD(self.cfg, specs, samples=["nope"])
        with self.assertRaises(op.OptimizeError) as cm:
            LD(self.cfg, specs, set_id=99, window=[102., 107.])
        self.assertIn("trs_99", str(cm.exception))

    def test_base_selection_errors_and_clash(self):
        specs = op.parse_variables(self.VARS[:1])
        res = op.optimize(LD(self.cfg, specs), top_n=1)
        with tempfile.TemporaryDirectory() as d:
            base = os.path.join(d, "base.json")
            with open(base, "w") as f:
                json.dump({"schema": "mu2eevtana.selections/1", "cuts": {"ele": {"var": "trk.charge", "max": 0}},
                           "sets": [{"id": 5, "name": "b", "cuts": ["ele"]}]}, f)
            doc = op.selection_json(res["candidates"], 9600, base=base, base_set="b")
            self.assertEqual(doc["sets"][0]["cuts"][0], "ele")
            self.assertEqual(doc["sets"][0]["id"], 9600)
            with self.assertRaises(op.OptimizeError):
                op.selection_json(res["candidates"], 9600, base=base, base_set="nothere")
            with self.assertRaises(op.OptimizeError):
                op.selection_json(res["candidates"], 9600, base=base)
        with self.assertRaises(op.OptimizeError):
            op.selection_json(res["candidates"], 10000)                          # id out of range: the validator refuses


@needs_sc
class Task(ToyBase):
    def test_registry(self):
        self.assertEqual(tasks.check_registry(), [])
        self.assertIn("optimize_selection", tasks.TASKS)

    def test_task_runs_and_writes(self):
        with tempfile.TemporaryDirectory() as wd:
            res = tasks.run_task("optimize_selection", self.cfg, wd, {"variables": json.dumps(self.VARS), "preselection": "none", "top_n": "2",
                                                                      "first_id": "9300"})
            self.assertEqual(res["status"], "success", res["message"])
            md = res["metadata"]
            for k in ("fom_train", "fom_test", "s", "b", "n_candidates", "eff"):
                self.assertIn(k, md)
            self.assertTrue(os.path.isfile(os.path.join(wd, "result.json")))
            with open(os.path.join(wd, "candidates.json")) as fh:
                cands = json.load(fh)
            self.assertEqual(len(cands["candidates"]), 2)
            self.assertEqual(cands["candidates"][0]["set_id"], 9300)
            with open(os.path.join(wd, "selections.json")) as fh:
                sel = json.load(fh)
            self.assertEqual([s["id"] for s in sel["sets"]], [9300, 9301])
            self.assertTrue(any("only the optimized cuts" in w for w in md["warnings"]))

    def test_task_errors_do_not_raise(self):
        with tempfile.TemporaryDirectory() as wd:
            for params in ({}, {"variables": "[{"}, {"variables": json.dumps([{"branch": "trk_crv_x", "type": "lower", "range": [0, 1]}])}):
                res = tasks.run_task("optimize_selection", self.cfg, wd, params)
                self.assertEqual(res["status"], "error")
                self.assertTrue(res["message"])

    def test_variables_from_file(self):
        with tempfile.TemporaryDirectory() as wd:
            path = os.path.join(wd, "vars.json")
            with open(path, "w") as f:
                json.dump(self.VARS[:1], f)
            res = tasks.run_task("optimize_selection", self.cfg, os.path.join(wd, "w"), {"variables": path, "preselection": "none"})
            self.assertEqual(res["status"], "success", res["message"])

    @needs_combine
    def test_check_top_n_runs_selection_test(self):
        with tempfile.TemporaryDirectory() as wd:
            res = tasks.run_task("optimize_selection", self.cfg, wd, {"variables": json.dumps(self.VARS), "preselection": "none", "top_n": "1",
                                                                      "check_top_n": "1", "timeout": "120"})
            self.assertEqual(res["status"], "success", res["message"])
            self.assertIn("limit_exp_0_c1", res["metadata"], res["metadata"].get("warnings"))
            self.assertGreater(res["metadata"]["limit_exp_0"], 0.)
            self.assertEqual(res["metadata"]["check_statistics"], "full input trees")       # no max_entries: nothing thinned
            files = glob.glob(os.path.join(wd, "check_c1", "hists", "**", "*.root"), recursive=True)
            self.assertTrue(files)
            for f in files:                                                                 # checks write no selected tree
                with uproot.open(f) as u:
                    self.assertFalse([k for k in u.keys() if "/trs_" in k], f)


@needs
class RefillArrays(ToyBase):
    """The refill of a cut on an array branch (std::vector<float>) with the VecOps helpers."""

    def test_array_cut(self):
        from mu2estat import refill as rf
        with tempfile.TemporaryDirectory() as out:
            cut = "Sum(trk_upstream_dts >= 40 && trk_upstream_dts <= 110) == 0 && trk_qual > 0.2"
            src = os.path.join(self.hist, "dio", "dio.root")
            rep = rf.refill([src], out, [{"in_set": "75", "out_set": "175", "cut": cut}], base_dir=self.hist)
            dts = self.bkg["trk_upstream_dts"]
            veto = ~np.asarray(ak.any((dts >= 40) & (dts <= 110), axis=1))
            exp = veto & (np.asarray(self.bkg["trk_qual"]) > np.float32(0.2))
            self.assertEqual(rep[0]["sets"][0]["entries_out"], int(exp.sum()))
            with uproot.open(os.path.join(out, "dio", "dio.root")) as f:
                tree = f["Ana/Hist/trs_175/tree"]
                self.assertEqual(tree.num_entries, int(exp.sum()))
                self.assertIn("trk_upstream_dts", tree.keys())               # the array branch is kept for chained refills
                kept = tree["trk_upstream_dts"].array()
                self.assertFalse(bool(ak.any((kept >= 40) & (kept <= 110))))
                h = f["Ana/Hist/trk_175/obs"]
                self.assertAlmostEqual(float(h.values().sum()), float(exp.sum()))

    def test_vecops_names_allowed_unknown_refused(self):
        from mu2estat import refill as rf
        br = {"trk_upstream_dts", "trk_qual"}
        for cut in ("Sum(trk_upstream_dts > 1) == 0", "Any(trk_upstream_dts > 1)", "All(trk_upstream_dts < 1)",
                    "Max(trk_upstream_dts) < 100", "Min(trk_upstream_dts) > 3", "Mean(trk_upstream_dts) > 3",
                    "ROOT::VecOps::Sum(trk_upstream_dts > 1) == 0", "trk_upstream_dts.size() == 0"):
            self.assertEqual(rf.cut_branches(cut, br), [], cut)
        self.assertEqual(rf.cut_branches("Sum(trk_nosuch > 1) == 0", br), ["trk_nosuch"])


if __name__ == "__main__":
    unittest.main()
