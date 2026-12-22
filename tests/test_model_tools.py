"""compare_models (library, task, CLI, MCP tool) and fit_process (library, CLI, MCP tool), and describe_config's knob lists.

Run: python -m unittest tests.test_model_tools   (in the Combine environment; the MCP parts need fastmcp)."""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import fastmcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False

from mu2estat import compare, config_builder as cb, mcp_server  # noqa: E402
from mu2estat.tasks import TASKS, check_registry, run_task  # noqa: E402
from test_config_builder import needs_root, write_all  # noqa: E402
from test_config_counting import example  # noqa: E402


def call(tool, args):
    from fastmcp import Client

    async def go():
        async with Client(mcp_server.make_server()) as c:
            r = await c.call_tool(tool, args, raise_on_error=False)
            if r.is_error:
                return {"__error__": " ".join(getattr(x, "text", "") for x in r.content)}
            return r.structured_content
    return asyncio.run(go())


def card_dir(path, lines):
    os.makedirs(path)
    with open(os.path.join(path, "combined.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


BASE = ["# Combine model written by builder A", "# R_mue used for signal: 1.0e-15", "imax *", "bin sr", "observation 10",
        "bin sr sr", "process signal bkg", "process 0 1", "rate 1.234567 20.5", "lumi lnN 1.1000 1.1000", "csm lnN - 1.2000",
        "rate group = lumi csm", "nuisance edit freeze yieldScale"]


class CardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="model_tools_cards_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def cmp(self, name, lines, **kw):
        a = card_dir(os.path.join(self.tmp, name + "_a"), BASE)
        b = card_dir(os.path.join(self.tmp, name + "_b"), lines)
        return compare.compare_models(a, b, **kw)

    def test_identical_ignores_builder_and_model_name_lines(self):
        lines = ["# Combine model written by builder B"] + BASE[1:]
        r = self.cmp("same", lines)
        self.assertTrue(r["identical"], r["verdict"])
        self.assertEqual(r["cards"]["files"]["combined.txt"]["status"], "identical")
        self.assertFalse(r["rates"]["available"])

    def test_whitespace_and_last_digits(self):
        lines = [x.replace("1.234567", "1.234568").replace("lumi lnN", "lumi   lnN") for x in BASE]
        r = self.cmp("digits", lines)
        entry = r["cards"]["files"]["combined.txt"]
        self.assertTrue(r["identical"])
        self.assertEqual(entry["n_lines_differing_in_last_digits"], 1)
        self.assertLess(entry["max_rel_diff"], 1e-5)

    def test_a_real_difference(self):
        r = self.cmp("diff", [x.replace("20.5", "21.5") for x in BASE])
        self.assertFalse(r["identical"])
        self.assertEqual(r["cards"]["n_files_differing"], 1)
        self.assertEqual(r["cards"]["files"]["combined.txt"]["diff"], ["-rate 1.234567 20.5", "+rate 1.234567 21.5"])
        self.assertIn("1 card file(s) differ", r["verdict"])
        r = self.cmp("tight", [x.replace("1.234567", "1.234999") for x in BASE], rel_tol=1e-7)        # 3.5e-4 > 1e-5
        self.assertFalse(r["identical"])

    def test_reordered_lines_and_group_members(self):
        lines = BASE[:9] + ["csm lnN - 1.2000", "lumi lnN 1.1000 1.1000", "rate group = csm lumi", BASE[-1]]
        r = self.cmp("order", lines)
        self.assertTrue(r["identical"], r["verdict"])
        self.assertEqual(r["cards"]["files"]["combined.txt"]["status"], "reordered")
        self.assertIn("different order", r["verdict"])

    def test_comment_differences_are_reported_but_do_not_count(self):
        r = self.cmp("comment", [x.replace("1.0e-15", "2.0e-15") for x in BASE])
        self.assertTrue(r["identical"])
        self.assertEqual(r["cards"]["n_files_with_comment_differences"], 1)
        self.assertIn("comment", r["verdict"])

    def test_missing_cards_and_bad_directories(self):
        a = card_dir(os.path.join(self.tmp, "m_a"), BASE)
        b = card_dir(os.path.join(self.tmp, "m_b"), BASE)
        with open(os.path.join(b, "sr.txt"), "w") as f:
            f.write("imax 1\\n")
        r = compare.compare_models(a, b)
        self.assertEqual(r["cards"]["files"]["sr.txt"]["status"], "only_b")
        self.assertFalse(r["identical"])
        with self.assertRaises(ValueError):
            compare.compare_models(a, os.path.join(self.tmp, "nowhere"))
        self.assertEqual(compare.model_dir(os.path.join(a, "combined.txt")), a)       # a card path names its directory

    def test_task_registered_and_consistent(self):
        self.assertIn("compare_models", TASKS)
        self.assertEqual(check_registry(), [])
        res = run_task("compare_models", os.path.join(self.tmp, "m_a"), os.path.join(self.tmp, "w1"), {})
        self.assertEqual(res["status"], "error")
        self.assertIn("other", res["message"])
        a = card_dir(os.path.join(self.tmp, "t_a"), BASE)
        b = card_dir(os.path.join(self.tmp, "t_b"), [x.replace("20.5", "21.5") for x in BASE])
        res = run_task("compare_models", a, os.path.join(self.tmp, "w2"), {"other": b, "max_listed": 3})
        self.assertEqual(res["status"], "success")
        self.assertEqual((res["metadata"]["identical"], res["metadata"]["n_card_files_differing"]), (0.0, 1))
        with open(os.path.join(self.tmp, "w2", "compare.json")) as f:
            self.assertFalse(json.load(f)["identical"])
        for m in TASKS["compare_models"].metrics:
            self.assertIn(m, res["metadata"])


@needs_root
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="model_tools_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)
        cls.cfg = example()
        cls.cfg["workspace"] = True
        cls.path = os.path.join(cls.tmp, "config.json")
        with open(cls.path, "w") as f:
            json.dump(cls.cfg, f)
        cls.out = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def build(self, name, **ov):
        if name not in self.out:
            self.out[name] = os.path.join(self.tmp, name)
            cb.build(self.out[name], config=self.path, hist_dir=self.dir, plots=0, **ov)
        return self.out[name]

    # -- compare_models -------------------------------------------------------------------------------------------------
    def test_identical_builds(self):
        a, b = self.build("a"), self.build("b")
        r = compare.compare_models(a, b)
        self.assertTrue(r["identical"], r["verdict"])
        self.assertEqual((r["shapes"]["n_diff"], r["rates"]["n_diff"], r["workspace"]["n_diff"]), (0, 0, 0))
        self.assertGreater(r["rates"]["processes_compared"], 4)
        self.assertEqual(r["shapes"]["max_rel_diff"], 0.)

    def test_different_builds(self):
        a, b = self.build("a"), self.build("scaled", **{"scale.cosmics": 1.5})
        r = compare.compare_models(a, b)
        self.assertFalse(r["identical"])
        self.assertGreater(r["rates"]["n_diff"], 0)
        rates = {d["process"]: d for d in r["rates"]["diffs"]}
        self.assertAlmostEqual(rates["sr/cosmics"]["b"] / rates["sr/cosmics"]["a"], 1.5, places=6)
        self.assertGreater(r["cards"]["n_files_differing"], 0)
        self.assertIn("differ", r["verdict"])
        self.assertGreater(r["shapes"]["n_diff"] + r["workspace"]["n_diff"], 0)

    def test_workspace_parameters_and_fits(self):
        ov = {"shape.sr.cosmics": "fit", "function.sr.cosmics": "chebychev", "order.sr.cosmics": 2}
        a = self.build("fit2", **ov)
        b = self.build("fitexp", **{"shape.sr.cosmics": "fit", "function.sr.cosmics": "exponential"})
        r = compare.compare_models(a, b)
        self.assertFalse(r["identical"])
        self.assertGreater(r["rates"]["n_fit_diff"], 0)
        fit = next(d for d in r["rates"]["fit_diffs"] if d["process"] == "sr/cosmics")
        self.assertEqual(fit["function"], ("chebychev", "exponential"))
        self.assertGreater(r["workspace"]["n_diff"], 0)               # other variables, PDFs and a different shape
        self.assertGreater(r["workspace"]["channels"]["sr"]["dataset_max_rel_diff"], 1e-6)
        same = compare.compare_models(a, self.build("fit2b", **ov))
        self.assertTrue(same["identical"], same["verdict"])
        self.assertEqual(same["workspace"]["max_param_rel_diff"], 0.)

    def test_counting_models_compare(self):
        r = compare.compare_models(os.path.join(self.build("a"), "cc"), os.path.join(self.build("a"), "cc"))
        self.assertTrue(r["identical"])
        r = compare.compare_models(os.path.join(self.build("a"), "cc"), os.path.join(self.build("c", **{"counting_window": "full"}), "cc"))
        self.assertFalse(r["identical"])
        self.assertGreater(r["cards"]["n_files_differing"], 0)

    def test_cli_compare_models(self):
        a, b = self.build("a"), self.build("scaled", **{"scale.cosmics": 1.5})
        out = os.path.join(self.tmp, "cli_cmp")
        p = subprocess.run([sys.executable, "-m", "mu2estat", "compare-models", a, b, "--out", out, "--json", out + ".json"],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT_DIR))
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(out + ".json") as f:
            res = json.load(f)
        self.assertEqual((res["status"], res["metadata"]["identical"]), ("success", 0.0))
        self.assertTrue(os.path.isfile(os.path.join(out, "compare.json")))
        self.assertIn("differ", p.stdout)

    # -- fit_process ----------------------------------------------------------------------------------------------------
    FIT = {"shape.sr.cosmics": "fit", "function.sr.cosmics": "chebychev", "order.sr.cosmics": 2}

    def test_fit_process_reproduces_the_builder(self):
        built = self.build("fit2", **self.FIT)
        out = os.path.join(self.tmp, "fp1")
        rep = cb.fit_process(self.path, "sr", "cosmics", outdir=out, reference=built, hist_dir=self.dir, **self.FIT)
        self.assertEqual((rep["kind"], rep["fit"]["function"]), ("fit-binned", "chebychev"))
        self.assertEqual(rep["fit"]["fit_status"], 0)
        self.assertTrue(all(os.path.isfile(f) for f in rep["figures"]) and len(rep["figures"]) == 2, rep["figures"])
        ref = rep["reference"]
        self.assertTrue(ref["compared"] and ref["same_function"] and ref["same_status"] and ref["same_range"])
        self.assertEqual((ref["max_param_rel_diff"], ref["chi2_rel_diff"], ref["rate_rel_diff"]), (0., 0., 0.))
        self.assertGreater(ref["params_compared"], 1)
        self.assertEqual(rep["treatment"]["model"], "fit")
        # a different choice is a different fit and the reference says so
        rep3 = cb.fit_process(self.path, "sr", "cosmics", reference=built, hist_dir=self.dir,
                              **{"shape.sr.cosmics": "fit", "function.sr.cosmics": "exponential"})
        self.assertFalse(rep3["reference"]["same_function"])
        self.assertEqual(rep3["fit"]["function"], "exponential")
        self.assertNotIn("figures", rep3)                 # no outdir: no figures

    def test_fit_process_of_a_template_and_errors(self):
        rep = cb.fit_process(self.path, "sr", "dio", outdir=os.path.join(self.tmp, "fp2"), hist_dir=self.dir)
        self.assertEqual(rep["kind"], "template")
        self.assertGreater(rep["rate"], 0)
        self.assertTrue(rep["figures"])
        self.assertNotIn("fit", rep)
        with self.assertRaises(cb.ConfigError):
            cb.fit_process(self.path, "nowhere", "dio", hist_dir=self.dir)
        with self.assertRaises(cb.ConfigError):
            cb.fit_process(self.path, "sr", "nothing", hist_dir=self.dir)
        with self.assertRaises(cb.ConfigError):
            cb.fit_process(self.path, "sr", "dio", hist_dir=self.dir, **{"function.sr.nothing": "gauss"})

    def test_cli_fit_process(self):
        out = os.path.join(self.tmp, "cli_fp")
        args = [sys.executable, "-m", "mu2estat", "fit-process", self.path, "sr", "cosmics", "--out", out, "--json", out + ".json",
                "--param", f"hist_dir={self.dir}"] + [x for k, v in self.FIT.items() for x in ("--param", f"{k}={v}")]
        p = subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT_DIR))
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout[-400:])
        with open(out + ".json") as f:
            res = json.load(f)
        self.assertEqual(res["status"], "success")
        self.assertEqual((res["metadata"]["kind"], res["metadata"]["function"]), ("fit-binned", "chebychev"))
        self.assertTrue(any(f.endswith("_fit.png") for f in res["files"]))
        args[6] = "nope"                                  # no such process
        args[args.index("--out") + 1] = out + "2"
        args[args.index("--json") + 1] = out + "2.json"
        bad = subprocess.run(args, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT_DIR))
        self.assertEqual(bad.returncode, 1, bad.stderr)
        self.assertIn("no process 'nope'", bad.stdout)

    # -- the MCP tools ---------------------------------------------------------------------------------------------------
    @unittest.skipUnless(HAVE_MCP, "needs fastmcp")
    def test_mcp_tools(self):
        out = os.path.join(self.tmp, "mcp_fp")
        res = call("fit_process", {"config": self.path, "channel": "sr", "process": "cosmics", "out_dir": out,
                                   "overrides": dict(self.FIT, hist_dir=self.dir)})
        self.assertEqual(res["status"], "success", res)
        self.assertEqual(res["metadata"]["fit"]["function"], "chebychev")
        self.assertTrue(all(os.path.isfile(f) for f in res["files"]))
        self.assertEqual(call("fit_process", {"config": self.path, "channel": "sr", "process": "cosmics", "out_dir": out})["status"],
                         "error")                                                       # a non-empty out_dir is refused
        self.assertEqual(call("fit_process", {"config": "/nowhere.json", "channel": "sr", "process": "x"})["status"], "error")
        res = call("compare_models", {"a": self.build("a"), "b": self.build("scaled", **{"scale.cosmics": 1.5}),
                                      "out_dir": os.path.join(self.tmp, "mcp_cmp")})
        self.assertEqual((res["status"], res["metadata"]["identical"]), ("success", 0.0), res)
        self.assertGreater(res["metadata"]["n_rate_diffs"], 0)
        res = call("compare_models", {"a": self.build("a"), "b": self.build("b"), "out_dir": os.path.join(self.tmp, "mcp_cmp2")})
        self.assertEqual(res["metadata"]["identical"], 1.0)
        self.assertEqual(call("compare_models", {"a": "/nowhere", "b": self.build("b")})["status"], "error")
        self.assertIn("compare_models", [t["name"] for t in call("list_tasks", {})["tasks"]])

    @unittest.skipUnless(HAVE_MCP, "needs fastmcp")
    def test_kit_runs_compare_models_and_lists_counting_knobs(self):
        from mu2estat import kit
        self.assertIn("compare_models", TASKS)
        self.assertIn("other", kit.describe()["params"])
        d = kit.describe({"builder": "mu2estat.config_builder", "build_params": f"config={self.path}"})
        keys = [k["key"] for k in d["builder_knobs"]["knobs"]]
        for key in ("counting", "counting_window", "counting_window.sr"):
            self.assertIn(key, keys)


class KnobListTests(unittest.TestCase):
    """Every override that parse_overrides accepts for a config is listed by describe_config, and every knob with a value
    is accepted back."""

    def configs(self):
        for name in ("mumem_75", "mumep_40_rmcfree", "mumep_40_env"):
            yield name, os.path.join(ROOT_DIR, "examples", "run1a", f"{name}.json")

    def test_listed_knobs_are_accepted(self):
        for name, path in self.configs():
            d = cb.describe_config(path)
            self.assertEqual(d["problems"], [])
            for k in d["knobs"]:
                v = k["value"]
                if v is None:
                    continue
                v = int(v) if isinstance(v, bool) else ",".join(map(str, v)) if isinstance(v, list) else v
                self.assertTrue(cb.validate_report(path, {k["key"]: v})["ok"], (name, k["key"], v))

    def test_every_override_family_is_listed(self):
        want = {"scale", "exposure", "npot", "rate", "enable", "ngen", "generated_livetime", "events", "spectrum_width", "lnN",
                "window_lo", "window_hi", "bin_width", "signal_scale", "livetime_scale", "hist_dir", "mc_stats", "plots", "npot_scale",
                "poi_lo", "poi_hi", "workspace", "binned", "shape", "function", "order", "fit_range_lo", "fit_range_hi", "fit_range",
                "shape_hists", "shape_combine", "params", "tail", "envelope", "data", "data_model", "counting", "counting_window"}
        heads = set()
        for name, path in self.configs():
            heads |= {k["key"].split(".")[0] for k in cb.describe_config(path)["knobs"]}
        self.assertEqual(want - heads, set(), "override families no example config lists")
        # the families that exist only for some configs
        d = cb.describe_config(example(counting=False))
        self.assertTrue({"counting", "counting_window.sr", "shape_combine.sr.cosmics", "params.sr.dio"} <= {k["key"] for k in d["knobs"]})

    def test_rate_knobs_need_a_rate_block(self):
        cfg = example()
        self.assertFalse([k for k in cb.describe_config(cfg)["knobs"] if k["key"].startswith("rate_from")])
        cfg["channels"][0]["processes"][2]["rate"] = {"from": ["trk_50/obs"], "scale": 0.2}
        d = cb.describe_config(cfg)
        self.assertEqual(d["problems"], [])
        keys = [k["key"] for k in d["knobs"]]
        self.assertIn("rate_from.sr.cosmics", keys)
        self.assertIn("rate_scale.sr.cosmics", keys)


if __name__ == "__main__":
    unittest.main()
