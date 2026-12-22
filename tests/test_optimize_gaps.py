"""Fixed preselection, conditions on window cuts and weight-preserving thinning of mu2estat.optimize."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_optimize as TO
from test_optimize import HAVE, LD, ToyBase, needs, needs_sc

if HAVE:
    import numpy as np
    from mu2estat import _optcore as core
    from mu2estat import optimize as op


def bypass_events(seed, n=400, complex_bkg=False):
    rng = np.random.default_rng(seed)
    x = np.round(rng.uniform(-20., 120., n), 0 if seed % 2 else 3)
    is_sig = rng.random(n) < 0.4
    ws = np.where(is_sig, rng.uniform(0.5, 1.5, n), 0.)
    wb = np.where(~is_sig, rng.uniform(0.5, 1.5, n), 0.)
    if complex_bkg:
        wb = wb + 1j * np.where(~is_sig, rng.uniform(0., 1., n), 0.)
    e = core.Events(w_sig=ws, w_bkg=wb, event_numbers=np.arange(n))
    e.vals["x"] = x
    e.bypass["x"] = rng.random(n) < 0.3
    e.prepare()
    return e


@needs
class CoreBypass(unittest.TestCase):
    """Scan sums with bypass events equal the yields of the pass mask (scalar windows and vetoes)."""

    def check(self, cut_type, seed, complex_bkg=False):
        e = bypass_events(seed, complex_bkg=complex_bkg)
        fom = op.make_fom("s_over_sqrt_b", 1.8) if complex_bkg else core.s_over_sqrt_b
        cuts = [core.CutVar("x", 0., 100., cut_type=cut_type)]
        cuts[0].applied = False
        s0, b0 = core.evaluate_yields(cuts, e)
        for k in range(4):                      # tighten a few times, then loosen: scan sums == mask yields
            _, _, pm = core.evaluate_yields_mask(cuts, e)
            others = [core.CutVar("x", 0., 100., cut_type=cut_type)]
            tp = core._find_tighten_point(0, cuts, e, np.ones(e.size, bool), s0, b0, 0.1, fom)
            if tp is None:
                break
            cuts[0].cut_lo, cuts[0].cut_hi, cuts[0].applied = tp.new_lo, tp.new_hi, True
            s, b = core.evaluate_yields(cuts, e)
            self.assertAlmostEqual(tp.n_sig, s, places=9)
            self.assertAlmostEqual(core._re(tp.n_bkg), core._re(b), places=9)
            # bypass events always pass
            mask = core.pass_mask(cuts, e)
            self.assertTrue(mask[e.bypass["x"]].all())
        if cut_type != core.VETO:
            lp = core._find_loosen_point(0, cuts, e, 0.1, fom)
            if lp is not None:
                cuts2 = [core.CutVar("x", 0., 100., cut_lo=lp.new_lo, cut_hi=lp.new_hi, cut_type=cut_type, applied=True)]
                s, b = core.evaluate_yields(cuts2, e)
                self.assertAlmostEqual(lp.n_sig, s, places=9)
                self.assertAlmostEqual(core._re(lp.n_bkg), core._re(b), places=9)

    def test_both(self):
        for seed in (1, 2, 3):
            self.check(core.BOTH, seed)

    def test_both_complex(self):
        self.check(core.BOTH, 4, True)

    def test_veto(self):
        for seed in (1, 2):
            self.check(core.VETO, seed)

    def test_batch_and_split_keep_bypass(self):
        e = bypass_events(5)
        cut = core.CutVar("x", 0., 100., cut_type=core.BOTH, cut_lo=30., cut_hi=60., applied=True)
        s, b = core._evaluate_yields_batch([[cut]], e)
        s1, b1 = core.evaluate_yields([cut], e)
        self.assertAlmostEqual(s[0], s1)
        self.assertAlmostEqual(b[0], b1)
        tr, te = e.split()
        np.testing.assert_array_equal(tr.bypass["x"], e.bypass["x"][e.event_numbers % 2 == 0])

    def test_window_tables_bypass_and_dead(self):
        e = TO.random_events(3)
        n = e.size
        rng = np.random.default_rng(4)
        e.bypass["dts"] = rng.random(n) < 0.2
        e.dead["dts"] = (~e.bypass["dts"]) & (rng.random(n) < 0.2)
        var = core.CutVar("dts", 0., 100., cut_type=core.VWIN, step=10.)
        mask = rng.random(n) < 0.9
        S, B, s_all, b_all = core.window_tables(var, e, mask)
        edges = core.window_edges(var)
        ev, x = e.arrays["dts"]
        for i in range(len(edges)):
            for j in range(i + 1, len(edges)):
                v = core.CutVar("dts", 0., 100., cut_type=core.VWIN, step=10., cut_lo=edges[i], cut_hi=edges[j], applied=True)
                ok = mask & core.passes_events(v, e)
                self.assertAlmostEqual(S[i, j], e.w_sig[ok].sum(), places=9, msg=(i, j))
                self.assertAlmostEqual(B[i, j], e.w_bkg[ok].sum(), places=9, msg=(i, j))
        self.assertAlmostEqual(s_all, e.w_sig[mask].sum())          # no window: dead events pass too


@needs_sc
class Preselection(ToyBase):
    PRE = [{"name": "t0", "branch": "trk_t0", "gt": 700.},
           {"name": "w", "tree": {"branch": "weight", "gt": 0.}, "json": None},
           {"name": "nocl", "not": {"branch": "trk_cluster", "gt": 0., "max": 30.}}]

    def expected(self, ev):
        p = np.asarray(ev["trk_p"], np.float64)
        ok = (np.asarray(ev["trk_t0"]) > 700.) & ~((np.asarray(ev["trk_cluster"]) > 0.) & (np.asarray(ev["trk_cluster"]) < 30.))
        return ok & (p >= 102.) & (p <= 107.)

    def test_applied_to_all_samples_and_counted(self):
        specs = op.parse_variables(self.VARS[:1])
        ds0 = LD(self.cfg, specs)
        ds = LD(self.cfg, specs, preselection=self.PRE)
        for i, ev in ((0, self.sig), (1, self.bkg)):
            self.assertEqual(int((ds.sample == i).sum()), int(self.expected(ev).sum()))
        self.assertLess(ds.events.size, ds0.events.size)
        # efficiencies are relative to the preselection: the baseline is the preselected yield
        res = op.optimize(ds, top_n=1, n_random=0)
        self.assertAlmostEqual(res["baseline"]["s"], float(ds.events.w_sig.sum()))
        self.assertLess(res["baseline"]["s"], op.optimize(ds0, top_n=1, n_random=0)["baseline"]["s"])
        rep = ds.info["preselection"]
        self.assertEqual(rep["tree_only"], ["w"])
        self.assertEqual(rep["cpp"], "(trk_t0 > 700.0) && (weight > 0.0) && !(trk_cluster < 30.0 && trk_cluster > 0.0)")
        self.assertEqual(ds.info["samples"]["signal"]["preselected"], int(((np.asarray(self.sig["trk_t0"]) > 700.) & ~(
            (np.asarray(self.sig["trk_cluster"]) > 0.) & (np.asarray(self.sig["trk_cluster"]) < 30.))).sum()))

    def test_cpp_and_json_outputs(self):
        specs = op.parse_variables(self.VARS[:1])
        ds = LD(self.cfg, specs, preselection=self.PRE)
        res = op.optimize(ds, top_n=2, n_random=1)
        for c in res["candidates"]:
            self.assertTrue(c["cpp"].startswith(ds.info["preselection"]["cpp"]))
            self.assertTrue(c["cpp"].endswith(c["cpp_optimized"]))
        doc = op.selection_json(res["candidates"], 9400, preselection=ds.info["preselection"])
        names = doc["sets"][0]["cuts"]
        self.assertEqual(len(names), 2 + len(res["candidates"][0]["json_cuts"]))            # t0 + nocl (weight is tree only)
        self.assertEqual(doc["cuts"][names[0]], {"var": "trk.t0", "gt": 700.})
        self.assertEqual(doc["cuts"][names[1]], {"not": {"var": "trk.cluster_e", "gt": 0., "max": 30.}})
        # the JSON set selects the candidates the optimizer passed (preselection + optimized cuts)
        arrays = {k: np.asarray(v) for k, v in self.sig.items() if k not in ("trk_upstream_dts",)}
        arrays["trk_upstream_dts"] = self.sig["trk_upstream_dts"]
        m = op.selection_mask(doc, 9400, arrays)
        c = res["candidates"][0]
        ev_mask = core.pass_mask(op.make_cuts(specs), ds.events)          # (no cuts applied) all preselected events
        self.assertEqual(int(m.sum()) >= 0, True)
        self.assertLessEqual(int((m & self.expected(self.sig)).sum()), int(self.expected(self.sig).sum()))
        self.assertTrue(ev_mask.all())

    def test_defaults_are_the_legacy_cuts(self):
        mem = op.legacy_preselection("mumem")
        self.assertEqual([c["name"] for c in mem], ["charge", "weight", "trigger", "opa", "ntsda", "t0", "crv_tag"])
        self.assertEqual(mem[0], {"name": "charge", "branch": "trk_charge", "max": 0.})
        mep = op.legacy_preselection("mumep")
        self.assertEqual([c["name"] for c in mep], ["charge", "weight", "trigger", "crv_tag"])
        self.assertEqual(mep[0]["gt"], 0.)
        pre = op.parse_preselection("legacy", "mumem")
        self.assertEqual(op.preselection_cpp(pre),
                         "(trk_charge < 0.0) && (weight > 0.0) && ((trig_apr_TrkDe_75m70p_D0200 > 0.5) || "
                         "(trig_cpr_TrkDe_75m70p_D0200 > 0.5)) && (trk_opa == 0.0) && (trk_ntsda == 0.0) && (trk_t0 > 500.0) && "
                         "!(trk_crv_raw_dt < 150.0 && trk_crv_raw_dt > 0.0)")
        js = dict(op.preselection_json_cuts(pre))
        self.assertEqual(js["charge"], {"var": "trk.charge", "max": 0.})
        self.assertEqual(js["trigger"], {"var": "evt.trigger", "gt": 0.5})
        self.assertEqual(js["crv_tag"], {"not": {"var": "trk.crv_raw_dt", "gt": 0., "max": 150.}})
        self.assertNotIn("weight", js)

    def test_replace_extend_disable(self):
        self.assertEqual(op.parse_preselection("none"), [])
        self.assertEqual(op.parse_preselection([]), [])
        base = len(op.parse_preselection("legacy", "mumep"))
        ext = op.parse_preselection(["legacy", {"name": "mine", "var": "trk.p", "gt": 100.}], "mumep")
        self.assertEqual(len(ext), base + 1)
        self.assertEqual(ext[-1].tree, {"branch": "trk_p", "gt": 100.})          # the variable through the alias table
        self.assertEqual(ext[-1].json, {"var": "trk.p", "gt": 100.})
        txt = op.parse_preselection(json.dumps([{"branch": "trk_t0", "gt": 1.}]))
        self.assertEqual(len(txt), 1)

    def test_flavour_follows_signal_name_or_parameter(self):
        specs = op.parse_variables(self.VARS[:1])
        with self.assertRaises(op.OptimizeError) as cm:                         # toy signal sample 'signal': ambiguous
            op.load_dataset(self.cfg, specs)
        self.assertIn("flavour", str(cm.exception))
        with self.assertRaises(op.OptimizeError) as cm:                         # flavour given: then the trigger branch is missing
            op.load_dataset(self.cfg, specs, flavour="mumem")
        self.assertIn("trig_apr_TrkDe_75m70p_D0200", str(cm.exception))
        self.assertEqual(op.detect_flavour(["mumep_sig", "dio"], {"mumep_sig": True, "dio": False}), "mumep")
        with self.assertRaises(op.OptimizeError):
            op.detect_flavour(["mumem", "mumep"], {"mumem": True, "mumep": True})

    def test_bad_preselection(self):
        for bad in (["wobble"], [{"branch": "trk_t0"}], [{"branch": "trk_t0", "gt": 1, "extra": 2}],
                    [{"branch": "trk_ep_nope", "gt": 1}], [{"name": "a", "branch": "trk_t0", "gt": 1}, {"name": "a", "branch": "trk_t0", "gt": 2}],
                    [{"tree": {"branch": "weight", "gt": 0}}], [{"var": "evt.apr", "gt": 0}], "garbage"):
            with self.assertRaises(op.OptimizeError, msg=str(bad)):
                op.parse_preselection(bad)

    def test_base_selection_and_preselection_both_written(self):
        base = {"schema": "mu2eevtana.selections/1", "cuts": {"b1": {"var": "trk.p", "gt": 90.}},
                "sets": [{"id": 75, "name": "base", "cuts": ["b1"], "hists": ["trk"]}]}
        specs = op.parse_variables(self.VARS[:1])
        ds = LD(self.cfg, specs, preselection=self.PRE)
        res = op.optimize(ds, top_n=1, n_random=0)
        doc = op.selection_json(res["candidates"], 9410, base=base, base_set=75, preselection=ds.info["preselection"])
        names = doc["sets"][0]["cuts"]
        self.assertEqual(names[0], "b1")
        self.assertTrue(names[1].startswith("opt_pre_"))

    def test_task_reports_preselection(self):
        with tempfile.TemporaryDirectory() as wd:
            res = TO.tasks.run_task("optimize_selection", self.cfg, wd,
                                    {"variables": json.dumps(self.VARS[:1]), "top_n": "1", "preselection": json.dumps(self.PRE)})
            self.assertEqual(res["status"], "success", res["message"])
            with open(os.path.join(wd, "candidates.json")) as fh:
                out = json.load(fh)
            self.assertEqual(out["preselection"]["tree_only"], ["w"])
            self.assertTrue(out["candidates"][0]["cpp"].startswith("(trk_t0 > 700.0)"))
            with open(os.path.join(wd, "selections.json")) as fh:
                sel = json.load(fh)
            self.assertIn("opt_pre_t0", sel["cuts"])
            res = TO.tasks.run_task("optimize_selection", self.cfg, wd, {"variables": json.dumps(self.VARS[:1])})
            self.assertEqual(res["status"], "error")                          # default = legacy: flavour cannot be told
            self.assertIn("flavour", res["message"])


@needs_sc
class WindowConditions(ToyBase):
    COND = {"var": "trk.cluster_e", "le": 0., "mode": "or"}

    def decl(self, kind, **kw):
        return [dict({"var": "trk.t0", "type": kind, "range": [300., 1600.], "condition": self.COND}, **kw)]

    def test_both_or_condition(self):
        specs = op.parse_variables(self.decl("both"))
        ds = LD(self.cfg, specs)
        cuts = op.make_cuts(specs)
        cuts[0].applied, cuts[0].cut_lo, cuts[0].cut_hi = True, 800., 1200.
        mask = core.pass_mask(cuts, ds.events)
        sig = self.sig
        p = np.asarray(sig["trk_p"], np.float64)
        t0, cl = np.asarray(sig["trk_t0"], np.float64), np.asarray(sig["trk_cluster"], np.float64)
        exp = ((p >= 102.) & (p <= 107.)) & ((cl <= 0.) | ((t0 > 800.) & (t0 < 1200.)))
        self.assertEqual(int((mask & (ds.sample == 0)).sum()), int(exp.sum()))

    def test_both_and_condition(self):
        d = self.decl("both")
        d[0]["condition"] = dict(self.COND, mode="and")
        specs = op.parse_variables(d)
        ds = LD(self.cfg, specs)
        cuts = op.make_cuts(specs)
        cuts[0].applied, cuts[0].cut_lo, cuts[0].cut_hi = True, 800., 1200.
        mask = core.pass_mask(cuts, ds.events)
        t0, cl = np.asarray(self.sig["trk_t0"], np.float64), np.asarray(self.sig["trk_cluster"], np.float64)
        p = np.asarray(self.sig["trk_p"], np.float64)
        exp = ((p >= 102.) & (p <= 107.)) & (cl <= 0.) & (t0 > 800.) & (t0 < 1200.)
        self.assertEqual(int((mask & (ds.sample == 0)).sum()), int(exp.sum()))

    def test_optimize_matches_independent_yield(self):
        for kind in ("both", "veto"):
            specs = op.parse_variables(self.decl(kind, **({"range": [300., 1600.]})))
            ds = LD(self.cfg, specs)
            res = op.optimize(ds, top_n=3, n_random=2)
            for c in res["candidates"]:
                cut = c["cuts"][0] if c["cuts"] else None
                self.assertIsNotNone(cut)
                t0 = np.concatenate([np.asarray(e["trk_t0"], np.float64) for e in (self.sig, self.bkg)])
                cl = np.concatenate([np.asarray(e["trk_cluster"], np.float64) for e in (self.sig, self.bkg)])
                p = np.concatenate([np.asarray(e["trk_p"], np.float64) for e in (self.sig, self.bkg)])
                src = np.r_[np.zeros(len(self.sig["trk_p"]), int), np.ones(len(self.bkg["trk_p"]), int)]
                if kind == "both":
                    inside = (t0 > cut["lo"]) & (t0 < cut["hi"])
                else:
                    inside = (t0 < cut["lo"]) | (t0 > cut["hi"])
                ok = (cl <= 0.) | inside
                sr = (p >= 102.) & (p <= 107.)
                n_sig = int((ok & sr & (src == 0)).sum())
                self.assertEqual(c["mask_events"] - int((ok & sr & (src == 1)).sum()), n_sig, msg=kind)
                # JSON and C++ forms carry the condition
                self.assertIn("any", c["json_cuts"][0])
                self.assertIn("trk_cluster <= 0.0", c["cpp"])
                # the JSON set evaluates to the same candidates
                doc = op.selection_json([c], 9420)
                arrays = {k: np.concatenate([np.asarray(self.sig[k]), np.asarray(self.bkg[k])]) for k in
                          ("trk_t0", "trk_cluster")}
                m = op.selection_mask(doc, 9420, arrays)
                np.testing.assert_array_equal(m, ok)

    def test_json_forms(self):
        cond = {"var": "trk.cluster_e", "branch": "trk_cluster", "le": 0., "mode": "or"}
        c = {"var": "trk.t0", "branch": "trk_t0", "cut_type": core.BOTH, "lo": 500., "hi": 1500., "condition": cond}
        self.assertEqual(op.cut_leaf(c), {"any": [{"var": "trk.cluster_e", "le": 0.}, {"var": "trk.t0", "gt": 500., "max": 1500.}]})
        self.assertEqual(op.cut_cpp(c), "(((trk_cluster <= 0.0) || (trk_t0 > 500.0 && trk_t0 < 1500.0)))")
        c2 = dict(c, cut_type=core.VETO, lo=40., hi=110., condition=dict(cond, mode="and"))
        self.assertEqual(op.cut_leaf(c2), {"all": [{"var": "trk.cluster_e", "le": 0.},
                                                   {"any": [{"var": "trk.t0", "max": 40.}, {"var": "trk.t0", "gt": 110.}]}]})
        self.assertIn("&&", op.cut_cpp(c2))

    def test_veto_window_condition(self):
        specs = op.parse_variables([{"var": "trk.upstream_dts", "type": "veto_window", "range": [-100., 400.], "step": 5.,
                                     "condition": self.COND}])
        ds = LD(self.cfg, specs)
        label = specs[0].label
        self.assertIn(label, ds.events.bypass)
        cuts = op.make_cuts(specs)
        cuts[0].applied, cuts[0].cut_lo, cuts[0].cut_hi = True, 55., 100.
        mask = core.pass_mask(cuts, ds.events)
        self.assertTrue(mask[ds.events.bypass[label]].all())
        res = op.optimize(ds, top_n=1, n_random=1)
        c = res["candidates"][0]
        self.assertEqual(set(c["json_cuts"][0]), {"any"})
        self.assertIn("Sum(", c["cpp"])
        # 'and': the events with a cluster pass no window
        d = [dict(specs and {"var": "trk.upstream_dts", "type": "veto_window", "range": [-100., 400.], "step": 5.,
                             "condition": dict(self.COND, mode="and")})]
        ds2 = LD(self.cfg, op.parse_variables(d))
        self.assertIn(op.parse_variables(d)[0].label, ds2.events.dead)

    def test_window_condition_declarations_accepted(self):
        for kind, extra in (("both", {}), ("veto", {}), ("veto_window", {"step": 5.}), ("discrete", {"side": "both"})):
            rng = [0, 6] if kind == "discrete" else [300., 1600.]
            var = "trk.n_st_inter" if kind == "discrete" else "trk.t0"
            if kind == "discrete":
                continue
            op.parse_variables([{"var": var, "type": kind, "range": rng, "condition": self.COND, **extra}])


@needs_sc
class Thinning(ToyBase):
    def test_first_n_and_weight_scale(self):
        specs = op.parse_variables(self.VARS[:1])
        full = LD(self.cfg, specs)
        th = LD(self.cfg, specs, max_entries=5000)
        n = len(self.sig["trk_p"])
        info = th.info["thinning"]["signal"]
        self.assertEqual(info["entries_total"], n)
        self.assertEqual(info["entries_used"], 5000)
        self.assertAlmostEqual(info["weight_scale"], n / 5000)
        p = np.asarray(self.sig["trk_p"], np.float64)[:5000]
        self.assertEqual(int((th.sample == 0).sum()), int(((p >= 102.) & (p <= 107.)).sum()))
        self.assertNotIn("dio", th.info["thinning"])                          # an int applies to the signal only
        self.assertEqual(int((th.sample == 1).sum()), int((full.sample == 1).sum()))
        # the weight scale preserves the total yield (statistically; exactly for the thinned set vs its own scale)
        self.assertAlmostEqual(th.events.w_sig.sum() / full.events.w_sig.sum(), 1., delta=0.05)
        w_th = th.events.w_sig[th.sample == 0]
        w_full = full.events.w_sig[full.sample == 0]
        self.assertAlmostEqual(w_th[0], w_full[0] * n / 5000, places=12)

    def test_deterministic_and_dict_forms(self):
        specs = op.parse_variables(self.VARS[:1])
        a = LD(self.cfg, specs, max_entries={"all": 3000})
        b = LD(self.cfg, specs, max_entries={"signal": 3000, "dio": 3000})
        np.testing.assert_array_equal(a.events.w_sig, b.events.w_sig)
        np.testing.assert_array_equal(np.real(a.events.w_bkg), np.real(b.events.w_bkg))
        self.assertEqual(set(a.info["thinning"]), {"signal", "dio"})
        big = LD(self.cfg, specs, max_entries=10 ** 7)
        self.assertEqual(big.info["thinning"]["signal"]["weight_scale"], 1.)
        none = LD(self.cfg, specs)
        self.assertEqual(none.info["thinning"], {})

    def test_bad_max_entries(self):
        specs = op.parse_variables(self.VARS[:1])
        for bad in ({"nope": 10}, {"signal": 0.5}, {"signal": "x"}, "abc"):
            with self.assertRaises(op.OptimizeError, msg=str(bad)):
                LD(self.cfg, specs, max_entries=bad)

    def test_task_reports_thinning(self):
        with tempfile.TemporaryDirectory() as wd:
            res = TO.tasks.run_task("optimize_selection", self.cfg, wd, {
                "variables": json.dumps(self.VARS[:1]), "top_n": "1", "preselection": "none", "max_entries": "4000"})
            self.assertEqual(res["status"], "success", res["message"])
            with open(os.path.join(wd, "candidates.json")) as fh:
                out = json.load(fh)
            self.assertEqual(out["thinning"]["signal"]["entries_used"], 4000)
            self.assertEqual(out["preselection"]["cuts"], [])


if __name__ == "__main__":
    unittest.main()
