"""Legacy-style outputs of optimize_selection (mu2estat.optimize_outputs): ROC figures, cut validation, ROOT tree cross-check,
text summaries; parameters and metadata of the task."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_optimize import HAVE, LD, ToyBase, needs, needs_sc

if HAVE:
    import numpy as np
    from mu2estat import optimize as op
    from mu2estat import optimize_outputs as oo
    from mu2estat import tasks


def run(self, wd, **extra):
    params = {"variables": json.dumps(self.VARS), "preselection": "none", "top_n": "2", "n_grid": "300"}
    params.update(extra)
    return tasks.run_task("optimize_selection", self.cfg, wd, params)


@needs_sc
class Outputs(ToyBase):
    def test_default_files_and_metadata(self):
        with tempfile.TemporaryDirectory() as wd:
            res = run(self, wd)
            self.assertEqual(res["status"], "success", res["message"])
            names = {os.path.basename(f) for f in res["files"]}
            for n in ("roc.png", "roc_grid.png", "cut_validation.txt", "cut_validation_c1.txt", "cut_validation_c2.txt",
                      "summary.txt", "cut_strings.txt", "top_candidates.txt", "crosscheck.txt", "candidates.json", "selections.json"):
                self.assertIn(n, names)
                self.assertTrue(os.path.isfile(os.path.join(wd, n)), n)
            self.assertTrue(res["metadata"]["crosscheck_ok"], res["metadata"])
            self.assertFalse(any("MISMATCH" in w for w in res["metadata"]["warnings"]))
            for png in ("roc.png", "roc_grid.png"):
                with open(os.path.join(wd, png), "rb") as f:
                    self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertFalse(os.path.exists(os.path.join(wd, "roc.pdf")))

    def test_outputs_parameter(self):
        with tempfile.TemporaryDirectory() as wd:
            res = run(self, wd, outputs="summary", crosscheck_top_n="0")
            self.assertEqual(res["status"], "success", res["message"])
            have = set(os.listdir(wd))
            self.assertIn("summary.txt", have)
            for n in ("roc.png", "cut_validation.txt", "cut_strings.txt", "crosscheck.txt"):
                self.assertNotIn(n, have)
            self.assertNotIn("crosscheck_ok", res["metadata"])
        with tempfile.TemporaryDirectory() as wd:
            res = run(self, wd, outputs="none", crosscheck_top_n="0")
            self.assertEqual(res["status"], "success", res["message"])
            self.assertEqual(sorted(os.listdir(wd)), sorted(["candidates.json", "selections.json", "result.json"]) if "result.json" in os.listdir(wd)
                             else ["candidates.json", "selections.json"])
        with tempfile.TemporaryDirectory() as wd:
            res = run(self, wd, outputs="roc,bogus")
            self.assertEqual(res["status"], "error")
            self.assertIn("bogus", res["message"])

    def test_no_grid_no_split(self):
        with tempfile.TemporaryDirectory() as wd:
            res = run(self, wd, n_grid="0", split="false", crosscheck_top_n="0")
            self.assertEqual(res["status"], "success", res["message"])
            self.assertTrue(os.path.isfile(os.path.join(wd, "roc_grid.png")))
            with open(os.path.join(wd, "cut_validation_c1.txt")) as f:
                txt = f.read()
            self.assertIn("[all]", txt)
            self.assertNotIn("[train]", txt)

    def test_roc_figure_is_nonblank(self):
        import matplotlib.image as mpimg
        with tempfile.TemporaryDirectory() as wd:
            run(self, wd, crosscheck_top_n="0")
            img = mpimg.imread(os.path.join(wd, "roc.png"))
            self.assertGreater(float((img[..., :3] < 0.9).any(axis=-1).mean()), 0.01)     # curves and axes are drawn


@needs_sc
class Validation(ToyBase):
    def test_validation_matches_masks(self):
        specs = op.parse_variables(self.VARS)
        ds = LD(self.cfg, specs, preselection="none")
        res = op.optimize(ds, top_n=1, n_random=1)
        c = res["candidates"][0]
        v = c["validation"]
        self.assertEqual(set(v["baseline"]), {"all", "train", "test"})
        # the cumulative yield after the last cut and the total are the candidate's per-sample yields
        for n in ds.names:
            self.assertAlmostEqual(v["total"]["all"][n], c["yields"][n], places=9)
            self.assertAlmostEqual(v["cuts"][-1]["cumulative"]["all"][n], c["yields"][n], places=9)
        # the halves each estimate the full yield: their mean equals the full-sample yield
        for n in ds.names:
            self.assertAlmostEqual(0.5 * (v["total"]["train"][n] + v["total"]["test"][n]), c["yields"][n], places=9)
        # N-1 is looser than all cuts and the cumulative yield never grows along the cuts
        for k, row in enumerate(v["cuts"]):
            for n in ds.names:
                self.assertGreaterEqual(row["n_minus_1"]["all"][n], c["yields"][n] - 1e-9)
                prev = v["baseline"]["all"][n] if k == 0 else v["cuts"][k - 1]["cumulative"]["all"][n]
                self.assertLessEqual(row["cumulative"]["all"][n], prev + 1e-9)
        # the train-half total reproduces the candidate's training signal yield
        sig = [n for n in ds.names if ds.signal[n]]
        self.assertAlmostEqual(sum(v["total"]["train"][n] for n in sig), c["s_train"], places=7)

    def test_path_and_baseline_halves(self):
        specs = op.parse_variables(self.VARS)
        ds = LD(self.cfg, specs, preselection="none")
        res = op.optimize(ds, top_n=1, n_random=0)
        self.assertEqual(len(res["path"]), res["greedy_steps"])
        self.assertIn("train", res["baseline"])
        effs = [p["s_train"] for p in res["path"]]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(effs, effs[1:])))          # the signal only decreases
        rows = oo._path_rows(res)
        self.assertLessEqual(rows[0]["eff"], 1. + 1e-9)
        with tempfile.TemporaryDirectory() as wd:
            files = oo.write_strings(res, wd) + oo.write_top(res, wd)
            lines = [l for l in open(files[0]) if not l.startswith("#")]
            self.assertEqual(len(lines), len(res["path"]))
            self.assertIn(res["path"][0]["cpp"], lines[0])


@needs_sc
class Crosscheck(ToyBase):
    def setUp(self):
        self.ds = LD(self.cfg, op.parse_variables(self.VARS), preselection="none")
        self.res = op.optimize(self.ds, top_n=2, n_random=1)

    def test_agrees(self):
        cc = oo.crosscheck(self.res, self.ds, top_n=2)
        self.assertTrue(cc["ok"], cc)
        self.assertEqual(len(cc["rows"]), 2)
        self.assertLess(cc["max_rel_diff"], 1e-9)
        c = self.res["candidates"][0]
        self.assertAlmostEqual(cc["rows"][0]["s_root"], c["s"], places=6)
        self.assertEqual({p["sample"] for p in cc["rows"][0]["samples"]}, set(self.ds.names))

    def test_flags_a_mismatch(self):
        c = self.res["candidates"][0]
        c["cpp"] = "(trk_qual > 0.9) && (trk_t0 > 1500.)"     # not the cuts of the numpy result
        cc = oo.crosscheck(self.res, self.ds, top_n=1)
        self.assertFalse(cc["ok"])
        self.assertFalse(cc["rows"][0]["ok"])
        with tempfile.TemporaryDirectory() as wd:
            txt = open(oo.write_crosscheck(cc, wd)[0]).read()
            self.assertIn("MISMATCH", txt)

    def test_thinned_trees_are_cross_checked_with_the_same_entries(self):
        ds = LD(self.cfg, op.parse_variables(self.VARS), preselection="none", max_entries=5000)
        res = op.optimize(ds, top_n=1, n_random=0)
        self.assertTrue(oo.crosscheck(res, ds, top_n=1)["ok"])

    def test_task_warns_on_mismatch(self):
        orig = oo.crosscheck

        def bad(res, ds, top_n=1, tol=oo.CROSSCHECK_TOL):
            res["candidates"][0]["s"] *= 1.5
            return orig(res, ds, top_n, tol)
        oo.crosscheck = bad
        try:
            with tempfile.TemporaryDirectory() as wd:
                res = run(self, wd, outputs="summary")
        finally:
            oo.crosscheck = orig
        self.assertEqual(res["status"], "success", res["message"])
        self.assertFalse(res["metadata"]["crosscheck_ok"])
        self.assertTrue(any("cross-check MISMATCH" in w for w in res["metadata"]["warnings"]))


@needs_sc
class Summary(ToyBase):
    def test_summary_text(self):
        with tempfile.TemporaryDirectory() as wd:
            res = run(self, wd)
            txt = open(os.path.join(wd, "summary.txt")).read()
            for word in ("Optimization of set", "No cuts: N(signal)", "Greedy path", "Candidates", "Best selection",
                         "Tree cross-check", "all agree", "Files:"):
                self.assertIn(word, txt)
            cand = json.load(open(os.path.join(wd, "candidates.json")))
            self.assertIn(cand["candidates"][0]["cpp"], txt)
            self.assertIn("crosscheck", cand["candidates"][0])
            self.assertIn("validation", cand["candidates"][0])
            self.assertTrue(cand["path"])
            self.assertNotIn("grid_points", cand)


@needs
class ParseOutputs(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(oo.parse_outputs("all"), list(oo.OUTPUTS))
        self.assertEqual(oo.parse_outputs("none"), [])
        self.assertEqual(oo.parse_outputs("summary, roc"), ["roc", "summary"])
        with self.assertRaises(ValueError):
            oo.parse_outputs("x")


if __name__ == "__main__":
    unittest.main()
