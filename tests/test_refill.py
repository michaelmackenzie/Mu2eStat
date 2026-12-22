"""mu2estat.refill and the selection_test task on small synthetic Mu2eEvtAna files.

Run: python -m unittest tests.test_refill   (in the Combine environment; see AGENTS.md)."""

import array
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)

try:
    import numpy as np
    import ROOT
    HAVE_ROOT = True
except ImportError:
    HAVE_ROOT = False
HAVE_COMBINE = shutil.which("combine") is not None and shutil.which("text2workspace.py") is not None

if HAVE_ROOT:
    ROOT.gROOT.SetBatch(True)
    from mu2estat import refill as rf
    from mu2estat import tasks
    import importlib
    st = importlib.import_module("mu2estat.studies.selection_test")     # the package attribute is the function

needs_root = unittest.skipUnless(HAVE_ROOT, "needs ROOT")
needs_combine = unittest.skipUnless(HAVE_ROOT and HAVE_COMBINE, "needs a Combine environment")

BRANCHES = ("weight", "trk_p", "trk_t0", "trk_qual", "trk_d0", "trk_t0err")


def make_events(seed, n, weighted):
    rng = np.random.default_rng(seed)
    p = np.concatenate([rng.normal(104.5, 0.6, n // 2), rng.uniform(60., 130., n - n // 2)]).astype(np.float32)   # includes under/overflow
    ev = dict(trk_p=p, trk_t0=rng.uniform(400., 1700., n).astype(np.float32), trk_qual=rng.uniform(0., 1., n).astype(np.float32),
              trk_d0=rng.normal(0., 40., n).astype(np.float32), trk_t0err=rng.uniform(0.2, 1.8, n).astype(np.float32),
              weight=(rng.uniform(0.2, 1.8, n) if weighted else np.ones(n)).astype(np.float32))
    return ev


def write_file(path, ev, set_id=40, sys_set=False, norm=None, t0err=None):
    """Ana/Hist/trk_<set>/{p,obs,t0,d0,qual-less 'trkQual'}, trs_<set>/tree (the events), Ana/data/Norm (one entry)."""
    f = ROOT.TFile(path, "RECREATE")
    hist = f.mkdir("Ana").mkdir("Hist")
    f.mkdir("Ana/data")
    d = hist.mkdir(f"trk_{set_id}")
    d.cd()
    hs = {"p": ROOT.TH1F("p", f"trk_{set_id}: Track momentum", 150, 0., 150.),
          "obs": ROOT.TH1F("obs", f"trk_{set_id}: Track momentum", 100, 70., 120.),
          "t0": ROOT.TH1F("t0", f"trk_{set_id}: track t_{{0}}", 40, 0., 2000.),
          "d0": ROOT.TH1F("d0", f"trk_{set_id}: track d0", 40, -200., 200.),
          "chi2NDof": ROOT.TH1F("chi2NDof", "no branch for this one", 20, 0., 10.)}
    if t0err:   # "branch": filled from trk_t0err (current Mu2eEvtAna); "other": from another quantity (older versions)
        hs["t0err"] = ROOT.TH1F("t0err", f"trk_{set_id}: track t_{{0}} uncertainty", 100, 0., 2.)
    for h in hs.values():
        h.SetDirectory(d)
    hs["chi2NDof"].Fill(1.)
    t = hist.mkdir(f"trs_{set_id}")
    t.cd()
    tree = ROOT.TTree("tree", "tree")
    buf = {b: array.array("f", [0.]) for b in BRANCHES}
    for b in BRANCHES:
        tree.Branch(b, buf[b], f"{b}/F")
    for i in range(len(ev["weight"])):
        for b in BRANCHES:
            buf[b][0] = float(ev[b][i])
        tree.Fill()
        w = float(ev["weight"][i])
        hs["p"].Fill(float(ev["trk_p"][i]), w)
        hs["obs"].Fill(float(ev["trk_p"][i]), w)
        hs["t0"].Fill(float(ev["trk_t0"][i]), w)
        hs["d0"].Fill(float(ev["trk_d0"][i]), w)
        if t0err:
            hs["t0err"].Fill(float(ev["trk_t0err"][i]) * (1. if t0err == "branch" else 0.9), w)
    d.cd()
    for h in hs.values():
        h.Write()
    t.cd()
    tree.Write()
    if sys_set:
        s = hist.mkdir(f"sys_{set_id}")
        s.cd()
        h = ROOT.TH1F("obs_1", "variation", 100, 70., 120.)
        h.Fill(100.)
        h.Write()
    f.cd("Ana/data")
    norm = norm or dict(ngen=1000000, nntuple=200, nseen=200, nproc=200, proc_ok=1, ngen_ok=1, live_ok=0, livetime=0.)
    nt = ROOT.TTree("Norm", "Normalization information")
    ints = ["ngen", "nntuple", "nseen", "nproc", "proc_ok", "ngen_ok", "live_ok"]
    nb = {n: array.array("q", [int(norm[n])]) for n in ints}
    for n in ints:
        nt.Branch(n, nb[n], f"{n}/L")
    live = array.array("d", [float(norm["livetime"])])
    nt.Branch("livetime", live, "livetime/D")
    nt.Fill()
    nt.Write()
    f.Close()


def norm_values(path):
    f = ROOT.TFile.Open(path)
    t = f.Get("Ana/data/Norm")
    t.GetEntry(0)
    out = {b.GetName(): getattr(t, b.GetName()) for b in t.GetListOfBranches()}
    f.Close()
    return out


def th1(path, name):
    f = ROOT.TFile.Open(path)
    h = f.Get(name)
    h.SetDirectory(0)
    f.Close()
    return h


@needs_root
class RefillTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.ev = make_events(1, 3000, weighted=True)
        self.src = os.path.join(self.dir.name, "in", "ConvAna.cnv_ana.toy.m1.root")
        os.makedirs(os.path.dirname(self.src))
        write_file(self.src, self.ev)
        self.out = os.path.join(self.dir.name, "out")

    def run_refill(self, cut, out_set="41", **kw):
        return rf.refill([self.src], self.out, [dict(in_set=40, out_set=out_set, cut=cut)], base_dir=os.path.dirname(self.src), **kw)

    def test_cut_one_reproduces_the_histograms_bin_identically(self):
        rep = self.run_refill("1")
        dst = os.path.join(self.out, "ConvAna.cnv_ana.toy.m1.root")
        cmp = rf.compare_sets(self.src, 40, dst, 41)
        self.assertEqual(cmp["n_hists"], 4)                 # p, obs, t0, d0; chi2NDof has no branch
        self.assertTrue(cmp["identical"], cmp)
        self.assertEqual(cmp["max_rel_diff"], 0.)
        s = rep[0]["sets"][0]
        self.assertEqual(sorted(s["refilled"]), ["d0", "obs", "p", "t0"])
        self.assertIn("chi2NDof", s["not_refilled"])
        self.assertTrue(s["sanity"]["ok"], s["sanity"])
        self.assertEqual(s["entries_out"], 3000)
        # under/overflow are re-filled too
        o = th1(dst, "Ana/Hist/trk_41/obs")
        self.assertGreater(o.GetBinContent(0) + o.GetBinContent(101), 0.)
        # the tree has all entries; the original set is untouched; the title follows the new set
        f = ROOT.TFile.Open(dst)
        self.assertEqual(f.Get("Ana/Hist/trs_41/tree").GetEntries(), 3000)
        self.assertEqual(f.Get("Ana/Hist/trk_41/p").GetTitle(), "trk_41: Track momentum")
        prov = json.loads(f.Get("Ana/refill_41").GetTitle())
        self.assertEqual((prov["in_set"], prov["out_set"], prov["cut"]), ("40", "41", "1"))
        f.Close()

    def test_cut_reduces_to_the_exact_weighted_sum(self):
        ev = self.ev
        keep = (ev["trk_t0"] > 700.) & (ev["trk_qual"] > 0.3)
        self.run_refill("trk_t0 > 700 && trk_qual > 0.3")
        dst = os.path.join(self.out, "ConvAna.cnv_ana.toy.m1.root")
        want = float(ev["weight"][keep].astype(np.float64).sum())
        for name in ("p", "obs", "t0", "d0"):
            h = th1(dst, f"Ana/Hist/trk_41/{name}")
            self.assertAlmostEqual(h.Integral(0, h.GetNbinsX() + 1), want, delta=1e-4 * want)
            self.assertEqual(h.GetEntries(), keep.sum())
        # chained refill from the selected tree: same result as the combined cut
        rf.refill([dst], os.path.join(self.dir.name, "out2"), [dict(in_set=41, out_set=42, cut="trk_d0 > 0")])
        keep2 = keep & (ev["trk_d0"] > 0.)
        h = th1(os.path.join(self.dir.name, "out2", "ConvAna.cnv_ana.toy.m1.root"), "Ana/Hist/trk_42/obs")
        self.assertAlmostEqual(h.Integral(0, h.GetNbinsX() + 1), float(ev["weight"][keep2].astype(np.float64).sum()), delta=1e-3)

    def test_norm_and_other_sets_are_copied_unchanged(self):
        self.run_refill("trk_t0 > 1000")
        dst = os.path.join(self.out, "ConvAna.cnv_ana.toy.m1.root")
        self.assertEqual(norm_values(dst), norm_values(self.src))
        a, b = th1(self.src, "Ana/Hist/trk_40/obs"), th1(dst, "Ana/Hist/trk_40/obs")
        self.assertEqual([a.GetBinContent(i) for i in range(102)], [b.GetBinContent(i) for i in range(102)])

    def test_unknown_branch_is_an_error_before_anything_is_written(self):
        with self.assertRaises(rf.RefillError) as cm:
            self.run_refill("trk_t0 > 700 && trk_nothing > 1")
        self.assertIn("trk_nothing", str(cm.exception))
        self.assertFalse(os.path.exists(self.out))
        self.assertEqual(rf.cut_branches("std::abs(trk_d0) < 3 && trk_qual > 0.1f && 1.e-3 < weight", set(BRANCHES)), [])

    def test_existing_out_set_is_an_error_unless_overwrite(self):
        with self.assertRaises(rf.RefillError) as cm:
            self.run_refill("1", out_set="40")
        self.assertIn("already exists", str(cm.exception))
        self.run_refill("trk_t0 > 700", out_set="41")
        again = os.path.join(self.dir.name, "again")
        with self.assertRaises(rf.RefillError):                       # 41 now exists in the file
            rf.refill([os.path.join(self.out, "ConvAna.cnv_ana.toy.m1.root")], again, [dict(in_set=40, out_set=41, cut="1")])
        rf.refill([os.path.join(self.out, "ConvAna.cnv_ana.toy.m1.root")], again, [dict(in_set=40, out_set=41, cut="1")], overwrite=True)
        self.assertEqual(th1(os.path.join(again, "ConvAna.cnv_ana.toy.m1.root"), "Ana/Hist/trk_41/p").GetEntries(), 3000)

    def test_missing_tree_weight_and_bad_specs(self):
        with self.assertRaises(rf.RefillError):
            rf.refill([self.src], self.out, [dict(in_set=99, out_set=100, cut="1")])         # no such set
        with self.assertRaises(rf.RefillError):
            rf.refill([self.src], self.out, [dict(in_set=40, out_set=41, cut="1"), dict(in_set=40, out_set=41, cut="1")])
        with self.assertRaises(rf.RefillError):
            rf.refill([self.src], self.out, [dict(in_set=40, out_set="x", cut="1")])
        noweight = os.path.join(self.dir.name, "nw.root")
        f = ROOT.TFile(noweight, "RECREATE")
        f.mkdir("Ana/Hist/trk_40")
        f.mkdir("Ana/Hist/trs_40").cd()
        t = ROOT.TTree("tree", "tree")
        x = array.array("f", [0.])
        t.Branch("trk_p", x, "trk_p/F")
        t.Fill()
        t.Write()
        f.mkdir("Ana/data").cd()
        ROOT.TTree("Norm", "n").Write()
        f.Close()
        with self.assertRaises(rf.RefillError) as cm:
            rf.refill([noweight], self.out, [dict(in_set=40, out_set=41, cut="1")])
        self.assertIn("weight", str(cm.exception))

    def test_sanity_check_reports_a_mismatch(self):
        bad = os.path.join(self.dir.name, "bad.root")
        shutil.copy(self.src, bad)
        f = ROOT.TFile.Open(bad, "UPDATE")
        f.cd("Ana/Hist/trk_40")
        h = f.Get("Ana/Hist/trk_40/p")
        h.Fill(100., 5.)                                          # the histogram no longer matches the tree
        h.Write("", ROOT.TObject.kOverwrite)
        f.Close()
        rep = rf.refill([bad], os.path.join(self.dir.name, "o3"), [dict(in_set=40, out_set=41, cut="1")])
        s = rep[0]["sets"][0]
        self.assertFalse(s["sanity"]["ok"])
        self.assertTrue(s["warnings"])

    def test_variations_are_copied_only_on_request(self):
        sysf = os.path.join(self.dir.name, "sys.root")
        write_file(sysf, self.ev, sys_set=True)
        rep = rf.refill([sysf], os.path.join(self.dir.name, "o4"), [dict(in_set=40, out_set=41, cut="trk_t0 > 700")])
        f = ROOT.TFile.Open(os.path.join(self.dir.name, "o4", "sys.root"))
        self.assertFalse(f.Get("Ana/Hist/sys_41"))                # not silently carried over
        f.Close()
        self.assertFalse(rep[0]["sets"][0].get("variations_copied"))
        rep = rf.refill([sysf], os.path.join(self.dir.name, "o5"), [dict(in_set=40, out_set=41, cut="1")], copy_variations=True)
        f = ROOT.TFile.Open(os.path.join(self.dir.name, "o5", "sys.root"))
        self.assertTrue(f.Get("Ana/Hist/sys_41/obs_1"))
        f.Close()
        self.assertTrue(any("copy" in w for w in rep[0]["sets"][0]["warnings"]))

    def test_t0err_is_refilled_only_when_the_input_was_filled_from_the_branch(self):
        for mode, expect in (("branch", True), ("other", False)):
            src = os.path.join(self.dir.name, mode, "ConvAna.cnv_ana.toy.m1.root")
            os.makedirs(os.path.dirname(src))
            write_file(src, self.ev, t0err=mode)
            out = os.path.join(self.dir.name, "out_" + mode)
            s = rf.refill([src], out, [dict(in_set=40, out_set=41, cut="trk_qual > 0.5")])[0]["sets"][0]
            self.assertEqual("t0err" in s["refilled"], expect, mode)
            self.assertEqual("t0err" in s["not_refilled"], not expect, mode)
            self.assertEqual(any("t0err" in w for w in s["warnings"]), not expect, mode)
            if expect:   # the cut applies to t0err like to the others
                h = th1(os.path.join(out, "ConvAna.cnv_ana.toy.m1.root"), "Ana/Hist/trk_41/t0err")
                sel = self.ev["trk_qual"] > 0.5
                self.assertAlmostEqual(h.Integral(0, 101), float(self.ev["weight"][sel].astype(np.float64).sum()), places=3)

    def test_hist_table_matches_the_code_of_the_study(self):
        ok, missing = rf.refillable(["trk_p", "trk_t0"])
        self.assertIn("p", ok)
        self.assertEqual(missing["dP"], ["trk_mc_dp"])


@needs_root
class SelectionTestHelpers(unittest.TestCase):
    CFG = {"channels": [{"name": "sr", "hist": "trk_40/obs", "processes": [
        {"sample": "s", "variations": [{"name": "v", "systematic": "Scale", "set": 40}]},
        {"sample": "b", "variations": [{"name": "w", "up": "sys_41/obs_1", "down": "sys_41/obs_2"}]}]}]}

    def test_registry_is_consistent(self):
        self.assertEqual(tasks.check_registry(), [])
        self.assertIn("selection_test", tasks.TASKS)

    def test_variation_detection_and_remap(self):
        self.assertEqual(st._uses_variations(self.CFG, {"40"}), ["40"])
        self.assertEqual(st._uses_variations(self.CFG, {"41"}), ["41"])
        self.assertEqual(st._uses_variations(self.CFG, {"50"}), [])
        cfg = {"channels": [{"hist": "trk_40/obs", "other": "trk_400/obs", "t": {"truth": "trk_10/MC_GenE"}}]}
        new, refs = st.remap_config(cfg, [dict(in_set="40", out_set="140")])
        self.assertEqual(new["channels"][0]["hist"], "trk_140/obs")
        self.assertEqual(new["channels"][0]["other"], "trk_400/obs")           # not a prefix match
        self.assertEqual(new["channels"][0]["t"]["truth"], "trk_10/MC_GenE")
        self.assertEqual(refs, ["trk_140/obs"])
        self.assertEqual(st.parse_refill(in_set="40", out_set="41", cut="1")[0]["cut"], "1")
        self.assertEqual(len(st.parse_refill(refill='[{"in_set":1,"out_set":2,"cut":"1"}]', in_set="3", out_set="4", cut="2")), 2)


def toy_config(hist_dir, with_variation=False):
    proc_s = {"sample": "signal"}
    if with_variation:
        proc_s["variations"] = [{"name": "sc", "up": "sys_40/obs_1", "down": "sys_40/obs_1"}]
    return {"schema": "mu2estat.config_builder/2", "name": "toy_sel", "hist_dir": hist_dir,
            "poi": {"range": [-20., 20.]},
            "samples": [{"name": "signal", "title": "Signal", "signal": True, "files": ["signal/ConvAna.cnv_ana.signal.root"],
                         "normalization": {"method": "ngen", "npot": 1e18, "rate": 1e-12}},
                        {"name": "dio", "title": "DIO", "files": ["dio/ConvAna.cnv_ana.dio.root"],
                         "normalization": {"method": "ngen", "npot": 1e18, "rate": 1e-6}}],
            "channels": [{"name": "sr", "hist": "trk_40/obs",
                          "observable": {"name": "p_sr", "lo": 100., "hi": 108., "bin_width": 1.0, "title": "p [MeV/c]"},
                          "processes": [proc_s, {"sample": "dio"}]}],
            "uncertainties": {"mc_stats": False}}


@needs_combine
class SelectionTestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.hist = os.path.join(self.dir.name, "hists_in")
        self.evs = {}
        for name, seed, w in (("signal", 5, False), ("dio", 6, True)):
            os.makedirs(os.path.join(self.hist, name))
            self.evs[name] = make_events(seed, 4000, w)
            write_file(os.path.join(self.hist, name, f"ConvAna.cnv_ana.{name}.root"), self.evs[name], sys_set=(name == "signal"))

    def write_cfg(self, **kw):
        path = os.path.join(self.dir.name, "cfg.json")
        with open(path, "w") as f:
            json.dump(toy_config(self.hist, **kw), f)
        return path

    def test_selection_test_runs_and_a_tighter_cut_changes_yields(self):
        cfg = self.write_cfg()
        work = os.path.join(self.dir.name, "w")
        res = tasks.run_task("selection_test", cfg, work, {"in_set": "40", "out_set": "41", "cut": "trk_t0 > 1000",
                                                          "overrides": "plots=0", "timeout": 120})
        self.assertEqual(res["status"], "success", res["message"])
        m = res["metadata"]
        for name in ("signal", "dio"):
            keep = self.evs[name]["trk_t0"] > 1000.
            want = float(self.evs[name]["weight"][keep].astype(np.float64).sum()) / float(self.evs[name]["weight"].astype(np.float64).sum())
            self.assertAlmostEqual(m[f"eff_{name}_41"], want, places=6)
        self.assertGreater(m["limit_exp_0"], 0.)
        self.assertGreater(m["yield_sr_signal"], 0.)
        # the same limit as the original set (cut 1) differs from the cut one; cut "1" reproduces the original model
        res1 = tasks.run_task("selection_test", cfg, os.path.join(self.dir.name, "w1"),
                              {"in_set": "40", "out_set": "41", "cut": "1", "overrides": "plots=0", "timeout": 120})
        self.assertEqual(res1["status"], "success", res1["message"])
        from mu2estat import config_builder
        ref = os.path.join(self.dir.name, "ref")
        config_builder.build(ref, config=cfg, plots="0")
        from mu2estat.studies import limits
        lim = limits(ref, os.path.join(self.dir.name, "wref"), timeout=120)
        self.assertAlmostEqual(res1["metadata"]["limit_exp_0"], lim["metadata"]["limit_exp_0"], places=6)
        self.assertNotAlmostEqual(res1["metadata"]["limit_exp_0"], m["limit_exp_0"], places=3)

    def test_errors_are_results(self):
        cfg = self.write_cfg()
        res = tasks.run_task("selection_test", cfg, os.path.join(self.dir.name, "e1"),
                             {"in_set": "40", "out_set": "41", "cut": "trk_bogus > 1"})
        self.assertEqual(res["status"], "error")
        self.assertIn("trk_bogus", res["message"])
        res = tasks.run_task("selection_test", cfg, os.path.join(self.dir.name, "e2"), {})
        self.assertEqual(res["status"], "error")

    def test_variations_on_a_refilled_set_are_refused(self):
        cfg = self.write_cfg(with_variation=True)
        res = tasks.run_task("selection_test", cfg, os.path.join(self.dir.name, "e3"),
                             {"in_set": "40", "out_set": "41", "cut": "1", "overrides": "plots=0"})
        self.assertEqual(res["status"], "error")
        self.assertIn("variation", res["message"])
        self.assertIn("copy_variations", res["message"])


if __name__ == "__main__":
    unittest.main()
