"""Minimal refill outputs, batched refills and parallel checks (`keep`, `refill_multi`, `config_hist_dirs`, `check_candidates`).

Run: python -m unittest tests.test_fast_checks   (in the Combine environment; see AGENTS.md)."""

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mu2estat import config_builder as cb  # noqa: E402
import test_refill as tr  # noqa: E402

needs_root, needs_combine = tr.needs_root, tr.needs_combine
if tr.HAVE_ROOT:
    import importlib
    import ROOT
    import numpy as np
    rf = tr.rf
    st = importlib.import_module("mu2estat.studies.selection_test")


def base_config():
    """A valid /2 config that reads from several directories in every way the builder can."""
    return {
        "schema": cb.SCHEMA, "name": "dirs", "description": "free text: trk_99/obs is not a reference", "hist_dir": "",
        "poi": {"range": [0., 20.]},
        "samples": [{"name": n, "files": [f"{n}.root"], "normalization": {"method": "ngen", "npot": 1e18, "rate": 1e-12},
                     **({"signal": True} if n == "sig" else {})} for n in ("sig", "dio", "cos", "rmc", "off")],
        "channels": [{
            "name": "sr", "hist": "trk_75/obs", "observable": {"name": "p", "lo": 100., "hi": 110., "bin_width": 1.},
            "processes": [
                {"sample": "sig", "variations": [{"name": "sc", "systematic": "Scale", "set": 75},
                                                 {"name": "mu", "up": "sys_76/obs_1", "down": "sys_76/obs_2"}]},
                {"sample": "dio", "tail": {"start": 102., "truth": "trk_10/MC_GenE", "response": "trk_10/dP", "rel_error": 0.2}},
                {"sample": "cos", "rate_fallback": {"hists": ["trk_1075/obs"], "divide_by": 754.},
                 "shape": {"model": "fit", "function": "chebychev", "order": 2, "hists": ["trk_75/obs", "trk_1075/obs"],
                           "combine": "sum"}},
                {"sample": "rmc", "hist": "trk_77/obs",
                 "rate": {"from": ["trk_4000/obs"], "scale_from": {"numerator": "trk_4001/obs", "denominator": "trk_4002/obs"}}},
                {"sample": "off", "hist": "evt_5/obs"},
            ]}],
    }


class ConfigHistDirs(unittest.TestCase):
    def test_every_reference_kind(self):
        cfg = cb.load_config(base_config())
        d = cb.config_hist_dirs(cfg)
        self.assertEqual(d["sig"], ["sys_75", "sys_76", "trk_75"])
        self.assertEqual(d["dio"], ["trk_10", "trk_75"])                 # tail truth/response and the channel's histogram
        self.assertEqual(d["cos"], ["trk_1075", "trk_75"])               # rate_fallback and shape.hists
        self.assertEqual(d["rmc"], ["trk_4000", "trk_4001", "trk_4002", "trk_77"])   # rate.from / scale_from, own hist
        self.assertEqual(d["off"], ["evt_5"])

    def test_overrides_and_disabled_samples(self):
        cfg = cb.load_config(base_config())
        d = cb.config_hist_dirs(cfg, {"tail.sr.dio": "0", "enable.off": "0", "shape_hists.sr.cos": "trk_75/obs"})
        self.assertEqual(d["dio"], ["trk_75"])                            # tail switched off: trk_10 is not read
        self.assertNotIn("off", d)
        self.assertEqual(d["cos"], ["trk_1075", "trk_75"])               # rate_fallback still reads trk_1075
        d2 = cb.config_hist_dirs(cfg, {"prior.mu": "off"})
        self.assertEqual(d2["sig"], ["sys_75", "trk_75"])                 # a switched-off variation is not read

    def test_unresolvable_and_unknown_references_are_errors(self):
        for bad in ("/Ana/data/foo", "obs", "mydir/obs"):
            cfg = cb.load_config(base_config())
            cfg["channels"][0]["processes"][0]["hist"] = bad
            with self.assertRaises(cb.ConfigError, msg=bad) as cm:
                cb.config_hist_dirs(cfg)
            self.assertIn(bad, str(cm.exception))
        cfg = cb.load_config(base_config())
        cfg["channels"][0]["new_block"] = {"extra": "trk_123/obs"}        # a key the walk does not know
        with self.assertRaises(cb.ConfigError) as cm:
            cb.config_hist_dirs(cfg)
        self.assertIn("trk_123/obs", str(cm.exception))


def tree_of(path):
    """{object path: class name} of a ROOT file (highest cycle of every key)."""
    out = {}

    def walk(d, prefix):
        for name in dict.fromkeys(k.GetName() for k in d.GetListOfKeys()):
            obj = d.Get(name)
            out[prefix + name] = obj.ClassName()
            if obj.InheritsFrom("TDirectory"):
                walk(obj, prefix + name + "/")
    f = ROOT.TFile.Open(path)
    walk(f, "")
    f.Close()
    return out


def add_extras(path, sets=(41, 10)):
    """Other histogram sets, the Ana-level TNamed records and a second Ana/data tree, as a real Mu2eEvtAna file has."""
    f = ROOT.TFile.Open(path, "UPDATE")
    hist = f.Get("Ana/Hist")
    for s in sets:
        d = hist.mkdir(f"trk_{s}")
        d.cd()
        h = ROOT.TH1D("MC_GenE", f"trk_{s}", 100, 70., 120.)          # a falling generated spectrum and a Gaussian response
        for b in range(1, 101):
            h.SetBinContent(b, 1000. * np.exp(-(h.GetBinCenter(b) - 70.) / 8.))
        h.Write()
        r = ROOT.TH1D("dP", "response", 40, -2., 2.)
        for b in range(1, 41):
            r.SetBinContent(b, np.exp(-0.5 * (r.GetBinCenter(b) / 0.4) ** 2))
        r.Write()
        e = hist.mkdir(f"evt_{s}")
        e.cd()
        ROOT.TH1F("nevt", "n", 5, 0., 5.).Write()
    f.cd("Ana")
    ROOT.TNamed("sets", "set list").Write()
    ROOT.TNamed("selection_config", "{}").Write()
    f.cd("Ana/data")
    t = ROOT.TTree("evtana", "evtana")
    import array
    v = array.array("f", [0.])
    t.Branch("x", v, "x/F")
    for i in range(5):
        v[0] = i
        t.Fill()
    t.Write()
    f.Close()


@needs_root
class KeepModes(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.src = os.path.join(self.dir.name, "in", "ConvAna.cnv_ana.toy.m1.root")
        os.makedirs(os.path.dirname(self.src))
        tr.write_file(self.src, tr.make_events(1, 3000, weighted=True), sys_set=True)
        add_extras(self.src)
        self.specs = [dict(in_set=40, out_set=140, cut="trk_t0 > 900")]

    def run_refill(self, name, **kw):
        out = os.path.join(self.dir.name, name)
        rep = rf.refill([self.src], out, self.specs, base_dir=os.path.dirname(self.src), **kw)
        return os.path.join(out, "ConvAna.cnv_ana.toy.m1.root"), rep

    def test_minimal_holds_only_the_listed_objects(self):
        path, rep = self.run_refill("min", keep="minimal", keep_sets=["trk_10"])
        got = tree_of(path)
        self.assertEqual(set(got), {
            "Ana", "Ana/sets", "Ana/selection_config", "Ana/refill_140",
            "Ana/data", "Ana/data/Norm", "Ana/data/evtana",
            "Ana/Hist", "Ana/Hist/trk_10", "Ana/Hist/trk_10/MC_GenE", "Ana/Hist/trk_10/dP",
            "Ana/Hist/trk_140", "Ana/Hist/trs_140", "Ana/Hist/trs_140/tree",
            *{f"Ana/Hist/trk_140/{h}" for h in rep[0]["sets"][0]["refilled"]}})
        self.assertEqual(rep[0]["kept_dirs"], ["trk_10"])
        self.assertEqual(rep[0]["keep"], "minimal")
        self.assertEqual(tr.norm_values(path), tr.norm_values(self.src))              # Norm intact
        f = ROOT.TFile.Open(path)
        self.assertEqual(f.Get("Ana/data/evtana").GetEntries(), 5)
        self.assertEqual(f.Get("Ana/sets").GetTitle(), "set list")
        f.Close()
        self.assertLess(os.path.getsize(path), os.path.getsize(self.src))
        self.assertEqual(rep[0]["bytes"], os.path.getsize(path))

    def test_keep_sets_by_id_by_name_and_errors(self):
        path, rep = self.run_refill("id", keep="minimal", keep_sets=[41, "sys_40"])
        self.assertEqual(rep[0]["kept_dirs"], ["evt_41", "sys_40", "trk_41"])          # an id keeps every kind that exists
        got = tree_of(path)
        self.assertIn("Ana/Hist/evt_41/nevt", got)
        self.assertIn("Ana/Hist/sys_40/obs_1", got)
        self.assertNotIn("Ana/Hist/trk_40", got)
        with self.assertRaises(rf.RefillError) as cm:
            self.run_refill("bad1", keep="minimal", keep_sets=["trk_999"])
        self.assertIn("trk_999", str(cm.exception))
        with self.assertRaises(rf.RefillError):
            self.run_refill("bad2", keep="minimal", keep_sets=[999])
        with self.assertRaises(rf.RefillError):
            self.run_refill("bad3", keep="all", keep_sets=["trk_10"])                  # keep_sets means nothing for a full copy
        with self.assertRaises(rf.RefillError):
            self.run_refill("bad4", keep="some")
        self.assertFalse(os.path.exists(os.path.join(self.dir.name, "bad1", "ConvAna.cnv_ana.toy.m1.root")))
        # an entry naming the new set is ignored (the refill makes it)
        _, rep2 = self.run_refill("new", keep="minimal", keep_sets=["trk_140", 140])
        self.assertEqual(rep2[0]["kept_dirs"], [])

    def test_default_is_the_full_copy_and_histograms_agree_between_modes(self):
        full, rep_full = self.run_refill("full")
        self.assertEqual(rep_full[0]["keep"], "all")
        src_objs = tree_of(self.src)
        self.assertTrue(set(src_objs) <= set(tree_of(full)))                              # everything is still there
        mini, _ = self.run_refill("min2", keep="minimal")
        self.assertLess(os.path.getsize(mini), os.path.getsize(full))
        self.assertEqual(tr.norm_values(mini), tr.norm_values(full))
        for h in rep_full[0]["sets"][0]["refilled"]:
            a, b = tr.th1(full, f"Ana/Hist/trk_140/{h}"), tr.th1(mini, f"Ana/Hist/trk_140/{h}")
            self.assertEqual(a.GetEntries(), b.GetEntries())
            self.assertEqual([a.GetBinContent(i) for i in range(a.GetNcells())], [b.GetBinContent(i) for i in range(b.GetNcells())])
        fa, fb = ROOT.TFile.Open(full), ROOT.TFile.Open(mini)
        self.assertEqual(fa.Get("Ana/Hist/trs_140/tree").GetEntries(), fb.Get("Ana/Hist/trs_140/tree").GetEntries())
        fa.Close()
        fb.Close()

    def test_copy_variations_reads_the_source_in_minimal_mode(self):
        path, rep = self.run_refill("var", keep="minimal", copy_variations=True)
        self.assertIn("Ana/Hist/sys_140/obs_1", tree_of(path))
        self.assertTrue(rep[0]["sets"][0]["variations_copied"])
        self.assertNotIn("Ana/Hist/sys_40", tree_of(path))


@needs_root
class BatchedRefill(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.src = os.path.join(self.dir.name, "in", "ConvAna.cnv_ana.toy.m1.root")
        self.src2 = os.path.join(self.dir.name, "in", "ConvAna.cnv_ana.toy2.m1.root")
        os.makedirs(os.path.dirname(self.src))
        tr.write_file(self.src, tr.make_events(1, 3000, weighted=True), t0err="branch")
        tr.write_file(self.src2, tr.make_events(2, 2000, weighted=False))
        # a second tree set in the first file (in_set 41), so the batch has two input trees
        rf.refill([self.src, self.src2], os.path.join(self.dir.name, "s41"), [dict(in_set=40, out_set=41, cut="trk_qual > 0.1")])
        self.src, self.src2 = (os.path.join(self.dir.name, "s41", os.path.basename(f)) for f in (self.src, self.src2))
        self.base = os.path.join(self.dir.name, "s41")
        self.cuts = [("40", "trk_t0 > 700"), ("40", "trk_qual > 0.5 && trk_d0 < 10."), ("41", "trk_p > 104."), ("40", "1")]

    def same_file(self, a, b):
        ta, tb = tree_of(a), tree_of(b)
        self.assertEqual(ta, tb)
        fa, fb = ROOT.TFile.Open(a), ROOT.TFile.Open(b)
        for path, cls in ta.items():
            if cls.startswith("TH1"):
                ha, hb = fa.Get(path), fb.Get(path)
                self.assertEqual(ha.GetEntries(), hb.GetEntries(), path)
                self.assertEqual([ha.GetBinContent(i) for i in range(ha.GetNcells())],
                                 [hb.GetBinContent(i) for i in range(hb.GetNcells())], path)
                self.assertEqual(ha.GetTitle(), hb.GetTitle())
            elif cls == "TTree":
                self.assertEqual(fa.Get(path).GetEntries(), fb.Get(path).GetEntries(), path)
        fa.Close()
        fb.Close()

    def test_batch_is_bin_identical_to_separate_refills(self):
        files = [self.src, self.src2]
        plans = [dict(outdir=os.path.join(self.dir.name, f"b{k}"), specs=[dict(in_set=i, out_set=f"5{k}", cut=c)],
                      keep="minimal" if k % 2 else "all") for k, (i, c) in enumerate(self.cuts)]
        # two specs of different sets in one plan
        plans.append(dict(outdir=os.path.join(self.dir.name, "b9"), keep="minimal",
                          specs=[dict(in_set=40, out_set=60, cut="trk_t0 < 1000"), dict(in_set=41, out_set=61, cut="trk_qual > 0.7")]))
        reps = rf.refill_multi(files, plans, base_dir=self.base)
        self.assertEqual(len(reps), len(plans))
        for k, p in enumerate(plans):
            alone = rf.refill(files, os.path.join(self.dir.name, f"a{k}"), p["specs"], base_dir=self.base, keep=p["keep"])
            for ra, rb in zip(reps[k], alone):
                self.same_file(ra["output"], rb["output"])
                for sa, sb in zip(ra["sets"], rb["sets"]):
                    self.assertEqual(sa, sb)                       # entries, weights, refilled lists, sanity, warnings
        # the t0err histogram is verified once per input and agrees
        self.assertIn("t0err", reps[0][0]["sets"][0]["refilled"])

    def test_trees_false_writes_no_tree_and_the_same_histograms(self):
        files = [self.src, self.src2]
        specs = [dict(in_set=40, out_set=70, cut="trk_t0 > 700"), dict(in_set=40, out_set=71, cut="trk_qual > 2.")]  # 71: nothing passes
        out = {}
        for trees in (True, False):
            out[trees] = rf.refill_multi(files, [dict(outdir=os.path.join(self.dir.name, f"t{trees}"), specs=specs, keep="minimal",
                                                      trees=trees)], base_dir=self.base)[0]
        for ra, rb in zip(out[True], out[False]):
            ta, tb = tree_of(ra["output"]), tree_of(rb["output"])
            self.assertIn("Ana/Hist/trs_70/tree", ta)
            self.assertNotIn("Ana/Hist/trs_70/tree", tb)
            self.assertNotIn("Ana/Hist/trs_70", tb)
            self.assertEqual({k: v for k, v in ta.items() if "/trs_7" not in k}, tb)
            self.assertEqual(ra["sets"], rb["sets"])
            fa, fb = ROOT.TFile.Open(ra["output"]), ROOT.TFile.Open(rb["output"])
            for o in (70, 71):
                for h in ra["sets"][0]["refilled"]:
                    x, y = fa.Get(f"Ana/Hist/trk_{o}/{h}"), fb.Get(f"Ana/Hist/trk_{o}/{h}")
                    self.assertEqual([x.GetBinContent(i) for i in range(x.GetNcells())],
                                     [y.GetBinContent(i) for i in range(y.GetNcells())], (o, h))
            fa.Close()
            fb.Close()
        self.assertEqual(out[False][0]["sets"][1]["entries_out"], 0)

    def test_plan_errors_are_raised_before_anything_is_written(self):
        out = os.path.join(self.dir.name, "e")
        plans = [dict(outdir=out + "1", specs=[dict(in_set=40, out_set=50, cut="1")]),
                 dict(outdir=out + "2", specs=[dict(in_set=40, out_set=51, cut="trk_nothing > 1")])]
        with self.assertRaises(rf.RefillError):
            rf.refill_multi([self.src], plans, base_dir=self.base)
        self.assertFalse(os.path.exists(out + "1"))
        with self.assertRaises(rf.RefillError):                    # two plans, one output file
            rf.refill_multi([self.src], [dict(outdir=out + "1", specs=[dict(in_set=40, out_set=50, cut="1")]),
                                         dict(outdir=out + "1", specs=[dict(in_set=40, out_set=51, cut="1")])])
        with self.assertRaises(rf.RefillError):
            rf.refill_multi([self.src], [])


@needs_combine
class ParallelChecks(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.hist = os.path.join(self.dir.name, "hists_in")
        for name, seed, w in (("signal", 5, False), ("dio", 6, True)):
            os.makedirs(os.path.join(self.hist, name))
            tr.write_file(os.path.join(self.hist, name, f"ConvAna.cnv_ana.{name}.root"), tr.make_events(seed, 4000, w))
            add_extras(os.path.join(self.hist, name, f"ConvAna.cnv_ana.{name}.root"), sets=(10, 99))
        cfg = tr.toy_config(self.hist)
        cfg["channels"][0]["processes"][1]["tail"] = {"start": 104., "truth": "trk_10/MC_GenE", "response": "trk_10/dP",
                                                      "rel_error": 0.2}
        self.cfg = os.path.join(self.dir.name, "cfg.json")
        with open(self.cfg, "w") as f:
            json.dump(cfg, f)
        self.cuts = ["trk_t0 > 900", "trk_t0 > 600 && trk_qual > 0.3", "trk_qual > 0.6"]
        self.opts = dict(overrides="plots=0", timeout=120)

    def keys(self, res):
        return {k: v for k, v in res["metadata"].items()
                if k.startswith(("limit_", "eff_", "yield_", "n_in", "n_out", "entries_", "sumw_"))}

    def test_parallel_equals_serial_equals_single_and_full_copy(self):
        cands = lambda tag: [dict(workdir=os.path.join(self.dir.name, f"{tag}{k}"), cut=c) for k, c in enumerate(self.cuts)]
        serial = st.check_candidates(self.cfg, cands("s"), "40", "41", jobs=1, **self.opts)
        parallel = st.check_candidates(self.cfg, cands("p"), "40", "41", jobs=3, **self.opts)
        for k, c in enumerate(self.cuts):
            self.assertEqual(serial[k]["status"], "success", serial[k]["message"])
            self.assertEqual(parallel[k]["status"], "success", parallel[k]["message"])
            single = st.selection_test(self.cfg, os.path.join(self.dir.name, f"one{k}"), in_set="40", out_set="41", cut=c,
                                       keep="all", **self.opts)
            self.assertEqual(single["status"], "success", single["message"])
            self.assertEqual(self.keys(serial[k]), self.keys(parallel[k]))
            self.assertEqual(self.keys(serial[k]), self.keys(single))                   # minimal batched == full single copy
            self.assertGreater(serial[k]["metadata"]["limit_exp_0"], 0.)
            for tag in ("s", "p"):
                self.assertTrue(os.path.isfile(os.path.join(self.dir.name, f"{tag}{k}", "result.json")))
        self.assertIn("limit_exp_0", self.keys(serial[0]))
        self.assertNotEqual(self.keys(serial[0])["limit_exp_0"], self.keys(serial[2])["limit_exp_0"])
        # what the minimal files hold: Norm, the tail's directory, the new set; not the unused set 99, nor the input set
        f = os.path.join(self.dir.name, "s0", "hists", "dio", "ConvAna.cnv_ana.dio.root")
        got = tree_of(f)
        self.assertIn("Ana/data/Norm", got)
        self.assertIn("Ana/Hist/trk_10/MC_GenE", got)
        self.assertIn("Ana/Hist/trk_41/obs", got)
        self.assertNotIn("Ana/Hist/trk_99", got)
        self.assertNotIn("Ana/Hist/trk_40", got)
        sig = tree_of(os.path.join(self.dir.name, "s0", "hists", "signal", "ConvAna.cnv_ana.signal.root"))
        self.assertNotIn("Ana/Hist/trk_10", sig)                                       # the signal has no tail: not kept
        full = tree_of(os.path.join(self.dir.name, "one0", "hists", "dio", "ConvAna.cnv_ana.dio.root"))
        self.assertIn("Ana/Hist/trk_99/MC_GenE", full)
        # checks write no selected tree by default (histograms only; the limit is the same as with the tree: full statistics)
        self.assertNotIn("Ana/Hist/trs_41/tree", got)
        self.assertNotIn("Ana/Hist/trs_41/tree", sig)
        self.assertIn("Ana/Hist/trs_41/tree", full)
        withtree = st.check_candidates(self.cfg, [dict(workdir=os.path.join(self.dir.name, "wt"), cut=self.cuts[1])], "40", "41",
                                       jobs=1, trees=True, **self.opts)[0]
        self.assertIn("Ana/Hist/trs_41/tree", tree_of(os.path.join(self.dir.name, "wt", "hists", "dio", "ConvAna.cnv_ana.dio.root")))
        self.assertEqual(self.keys(withtree), self.keys(serial[1]))

    def test_errors_are_per_candidate_and_jobs_are_capped(self):
        cands = [dict(workdir=os.path.join(self.dir.name, "g"), cut="trk_t0 > 900"),
                 dict(workdir=os.path.join(self.dir.name, "b"), cut="trk_bogus > 1")]
        res = st.check_candidates(self.cfg, cands, "40", "41", jobs=1, **self.opts)
        self.assertEqual([r["status"] for r in res], ["success", "error"])              # a bad cut does not stop the others
        self.assertIn("trk_bogus", res[1]["message"])
        res = st.check_candidates(self.cfg, [dict(workdir=os.path.join(self.dir.name, "x"), cut="1")], "99", "41", jobs=1,
                                  **self.opts)
        self.assertEqual(res[0]["status"], "error")
        seen = []
        with mock.patch.object(st, "_run_finish", side_effect=lambda model, ctxs, todo, lim, jobs, results: seen.append(jobs)):
            st.check_candidates(self.cfg, [dict(workdir=os.path.join(self.dir.name, "y"), cut="1")], "40", "41", jobs=64,
                                **self.opts)
        self.assertEqual(seen, [st.MAX_JOBS])
        self.assertEqual(st.MAX_JOBS, 8)


if __name__ == "__main__":
    unittest.main()
