"""config_builder samples that take their files from a workflow step's inputs ("input": pattern), the kit's `check`/`submit`
with such a config, and module-name builders in the MCP build_model/run_task.

Run: python -m unittest tests.test_config_inputs   (in the Combine environment; see AGENTS.md)."""

import asyncio
import copy
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mu2estat import config_builder as cb  # noqa: E402
from test_config_builder import HAVE_COMBINE, needs_root, write_all  # noqa: E402

try:
    import fastmcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False

INPUTS = os.path.join(ROOT_DIR, "examples", "config_builder_inputs.json")
MODULE = "mu2estat.config_builder"


def cfg_inputs():
    with open(INPUTS) as f:
        return json.load(f)


def names(*n):
    return [f"/h/ConvAna.cnv_ana.{x}.root" for x in n]


class ResolverTests(unittest.TestCase):
    def test_example_is_valid_without_inputs(self):
        self.assertEqual(cb.validate_config(cfg_inputs()), [])
        self.assertEqual(cb.validate_report(INPUTS, {"scale.cosmics": 1.2})["ok"], True)

    def test_labels_and_globs(self):
        r = cb.resolve_inputs(cfg_inputs(), names("signal", "dio", "cosmics"))
        self.assertEqual(r, {"signal": names("signal"), "dio": names("dio"), "cosmics": names("cosmics")})
        cfg = cfg_inputs()
        cfg["samples"][0]["input"] = "signal"                       # no wildcard: substring of the basename
        cfg["samples"][1]["input"] = "ConvAna.cnv_ana.d?o.root"     # glob on the basename
        cfg["samples"][2]["input"] = "/h/*cosmics*"                 # a '/' makes it a pattern on the whole path
        self.assertEqual(cb.resolve_inputs(cfg, names("signal", "dio", "cosmics"))["dio"], names("dio"))
        # the directory is not part of a basename pattern
        cfg["samples"][0]["input"] = "*h*"
        with self.assertRaisesRegex(cb.ConfigError, "sample 'signal'"):
            cb.resolve_inputs(cfg, ["/data/signal.root", "/data/dio.root", "/data/cosmics.root"])

    def test_parts_and_uris(self):
        cfg = cfg_inputs()
        cfg["samples"][2]["input"] = "*cosmics*"
        r = cb.resolve_inputs(cfg, "file:///h/a%20b.signal.root,/h/x.dio.root,root://host//p/c.cosmics.root,/h/x.dio.root,"
                              "/h/y.cosmics.root")
        self.assertEqual(r["signal"], ["/h/a b.signal.root"])
        self.assertEqual(r["dio"], ["/h/x.dio.root"])                  # duplicates dropped
        self.assertEqual(r["cosmics"], ["root://host//p/c.cosmics.root", "/h/y.cosmics.root"])

    def test_empty_match_names_the_sample(self):
        with self.assertRaises(cb.ConfigError) as cm:
            cb.resolve_inputs(cfg_inputs(), names("signal", "cosmics"))
        self.assertIn("sample 'dio'", str(cm.exception))
        self.assertIn("*dio*", str(cm.exception))
        # a disabled sample may match nothing
        r = cb.resolve_inputs(cfg_inputs(), names("signal", "cosmics"), enabled={"dio": False})
        self.assertEqual(r["dio"], [])

    def test_no_inputs_for_input_samples(self):
        with self.assertRaisesRegex(cb.ConfigError, "signal, dio, cosmics.*no input files"):
            cb.resolve_inputs(cfg_inputs(), [])
        self.assertEqual(cb.resolve_inputs(cfg_inputs(), [], enabled={"signal": False, "dio": False, "cosmics": False}),
                         {"signal": [], "dio": [], "cosmics": []})

    def test_ambiguous(self):
        cfg = cfg_inputs()
        cfg["samples"][1]["input"] = "*cnv_ana*"                       # also matches the signal and cosmics files
        with self.assertRaises(cb.ConfigError) as cm:
            cb.resolve_inputs(cfg, names("signal", "dio", "cosmics"))
        self.assertIn("matches several samples", str(cm.exception))
        self.assertIn("dio", str(cm.exception))

    def test_unused_inputs(self):
        extra = names("signal", "dio", "cosmics", "rpc")
        with self.assertRaisesRegex(cb.ConfigError, "match no sample.*rpc"):
            cb.resolve_inputs(cfg_inputs(), extra)
        r = cb.resolve_inputs(cfg_inputs(), extra, allow_unused=True)
        self.assertEqual(r["dio"], names("dio"))
        cfg = cfg_inputs()
        cfg["allow_unused_inputs"] = True
        self.assertEqual(cb.resolve_inputs(cfg, extra)["signal"], names("signal"))
        # config without input samples
        ex = os.path.join(ROOT_DIR, "examples", "config_builder_example.json")
        with open(ex) as f:
            plain = json.load(f)
        with self.assertRaisesRegex(cb.ConfigError, "nothing uses them"):
            cb.resolve_inputs(plain, names("signal"))
        self.assertEqual(cb.resolve_inputs(plain, []), {})
        self.assertEqual(cb.resolve_inputs(plain, names("signal"), allow_unused=True), {})

    def test_expected_needs_one_file(self):
        cfg = cfg_inputs()
        cfg["samples"][1]["normalization"] = {"method": "expected", "events": 10}
        with self.assertRaisesRegex(cb.ConfigError, "sample 'dio'.*exactly one"):
            cb.resolve_inputs(cfg, names("signal", "cosmics") + ["/h/1.dio.root", "/h/2.dio.root"])
        self.assertEqual(cb.resolve_inputs(cfg, names("signal", "dio", "cosmics"))["dio"], names("dio"))

    def test_schema(self):
        def problems(mutate):
            cfg = cfg_inputs()
            mutate(cfg)
            return "\n".join(cb.validate_config(cfg))
        self.assertIn("exactly one of 'files'", problems(lambda c: c["samples"][0].update(files=["a.root"])))
        self.assertIn("exactly one of 'files'", problems(lambda c: c["samples"][0].pop("input")))
        self.assertIn("samples[dio].input", problems(lambda c: c["samples"][1].update(input="")))
        self.assertIn("allow_unused_inputs", problems(lambda c: c.update(allow_unused_inputs="yes")))
        self.assertIn("inputs_param", problems(lambda c: c.update(inputs_param="a b")))
        self.assertEqual(problems(lambda c: c.update(inputs_param="my_files", allow_unused_inputs=False)), "")

    def test_overrides_and_param_name(self):
        ov = cb.parse_overrides(cfg_inputs(), {"hist_files": "/a/x.dio.root,/a/y.dio.root", "scale.dio": "2"})
        self.assertEqual(ov["inputs"], ["/a/x.dio.root", "/a/y.dio.root"])
        self.assertEqual(ov["scale"], {"dio": 2.0})
        with self.assertRaisesRegex(cb.ConfigError, "unknown override 'myfiles'"):
            cb.parse_overrides(cfg_inputs(), {"myfiles": "a"})
        cfg = dict(cfg_inputs(), inputs_param="myfiles")
        self.assertEqual(cb.parse_overrides(cfg, {"myfiles": "a"})["inputs"], ["a"])
        with self.assertRaises(cb.ConfigError):
            cb.parse_overrides(cfg, {"hist_files": "a"})                 # the default name is no longer the parameter
        self.assertEqual(cb.parse_overrides(cfg_inputs(), {"inputs_param": "q", "q": "z"})["inputs"], ["z"])
        self.assertEqual(cb.parse_overrides(cfg_inputs(), {"allow_unused_inputs": "1"})["allow_unused_inputs"], True)

    def test_check_inputs_report(self):
        r = cb.check_inputs(INPUTS, names("signal", "dio", "cosmics"))
        self.assertTrue(r["ok"])
        self.assertEqual(r["samples"]["dio"], names("dio"))
        r = cb.check_inputs(INPUTS, names("signal", "dio", "cosmics"), {"enable.cosmics": "0", "allow_unused_inputs": "1"})
        self.assertTrue(r["ok"])
        r = cb.check_inputs(INPUTS, names("signal", "dio"))
        self.assertFalse(r["ok"])
        self.assertIn("sample 'cosmics'", r["message"])

    def test_describe_config(self):
        d = cb.describe_config(INPUTS)
        self.assertEqual(d["problems"], [])
        dio = next(s for s in d["samples"] if s["name"] == "dio")
        self.assertEqual(dio["files"], "from input *dio*")
        self.assertIsNone(dio["n_files"])
        self.assertEqual(d["inputs"], {"param": "hist_files", "samples": ["signal", "dio", "cosmics"], "allow_unused_inputs": False})
        keys = [k["key"] for k in d["knobs"]]
        self.assertIn("hist_files", keys)
        self.assertIn("allow_unused_inputs", keys)
        self.assertIn("scale.dio", keys)
        # a config with files lists them and has no input knobs
        ex = cb.describe_config(os.path.join(ROOT_DIR, "examples", "config_builder_example.json"))
        self.assertEqual(ex["inputs"]["samples"], [])
        self.assertNotIn("hist_files", [k["key"] for k in ex["knobs"]])
        self.assertEqual(next(s for s in ex["samples"] if s["name"] == "dio")["n_files"], 1)


@needs_root
class BuildFromInputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="config_inputs_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)
        cls.files = {n: os.path.join(cls.dir, f"ConvAna.cnv_ana.{n}.root") for n in ("signal", "dio", "cosmics", "rpc")}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def inputs(self, *n):
        return ",".join(self.files[x] for x in n)

    def test_same_model_as_files_config(self):
        """Inputs through `hist_files` give the same yields as the same samples listed under `files`."""
        cfg = cfg_inputs()
        by_files = copy.deepcopy(cfg)
        for s in by_files["samples"]:
            s["files"] = [self.files[s["name"]]]
            del s["input"]
        _, a = cb.make_model(cfg, hist_files=self.inputs("signal", "dio", "cosmics"))
        _, b = cb.make_model(by_files)
        self.assertEqual(a["channels"]["sr"]["yields"], b["channels"]["sr"]["yields"])
        self.assertGreater(a["channels"]["sr"]["yields"]["dio"], 0)

    def test_failures_are_clear(self):
        with self.assertRaisesRegex(cb.ConfigError, "no input files were given"):
            cb.make_model(cfg_inputs())
        with self.assertRaisesRegex(cb.ConfigError, "sample 'cosmics'"):
            cb.make_model(cfg_inputs(), hist_files=self.inputs("signal", "dio"))
        with self.assertRaisesRegex(cb.ConfigError, "would be ignored"):
            cb.make_model(cfg_inputs(), hist_files=self.inputs("signal", "dio", "cosmics", "rpc"))
        cb.make_model(cfg_inputs(), hist_files=self.inputs("signal", "dio", "cosmics", "rpc"), allow_unused_inputs="1")
        # a disabled sample needs no files
        cb.make_model(cfg_inputs(), hist_files=self.inputs("signal", "dio"), **{"enable.cosmics": "0"})

    def test_inputs_param_and_build(self):
        cfg = dict(cfg_inputs(), inputs_param="my_files")
        out = os.path.join(self.tmp, "m")
        cb.build(out, config=cfg, my_files=self.inputs("signal", "dio", "cosmics"), **{"scale.dio": "2"})
        with open(os.path.join(out, "config_builder.json")) as f:
            info = json.load(f)
        self.assertEqual(info["samples"]["dio"]["weights"][0]["file"], self.files["dio"])


@unittest.skipUnless(HAVE_MCP, "needs fastmcp")
class KitAndMcpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="config_inputs_kit_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        cls._old = os.environ.get("MU2ESTAT_KIT_STATE_DIR")
        os.environ["MU2ESTAT_KIT_STATE_DIR"] = os.path.join(cls.tmp, "state")
        try:
            write_all(cls.dir)
        except ImportError:
            pass
        cls.files = {n: os.path.join(cls.dir, f"ConvAna.cnv_ana.{n}.root") for n in ("signal", "dio", "cosmics", "rpc")}

    @classmethod
    def tearDownClass(cls):
        if cls._old is None:
            os.environ.pop("MU2ESTAT_KIT_STATE_DIR", None)
        else:
            os.environ["MU2ESTAT_KIT_STATE_DIR"] = cls._old
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def refs(self, *n, scheme="file://"):
        return [{"name": os.path.basename(self.files[x]), "uri": scheme + self.files[x], "kind": "root"} for x in n]

    def call(self, tool, args):
        from fastmcp import Client
        from mu2estat import mcp_server

        async def go():
            async with Client(mcp_server.make_server()) as c:
                r = await c.call_tool(tool, args, raise_on_error=False)
                return r.data if r.data is not None else r.structured_content
        return asyncio.run(go())

    def params(self, **extra):
        return dict({"builder": MODULE, "config": INPUTS}, **extra)

    @needs_root
    def test_check_resolves_inputs(self):
        from mu2estat import kit
        env_ok = kit.check("n", self.params(), self.refs("signal"), self.refs("dio", "cosmics"))
        if not env_ok["ok"]:
            self.assertIn("environment", env_ok["message"])         # inputs resolved; only the Combine environment is missing
        bad = kit.check("n", self.params(), self.refs("signal"), self.refs("dio"))
        self.assertFalse(bad["ok"])
        self.assertIn("sample 'cosmics'", bad["message"])
        unused = kit.check("n", self.params(), self.refs("signal", "rpc"), self.refs("dio", "cosmics"))
        self.assertFalse(unused["ok"])
        self.assertIn("rpc", unused["message"])
        ok = kit.check("n", self.params(allow_unused_inputs="1"), self.refs("signal", "rpc"), self.refs("dio", "cosmics"))
        self.assertNotIn("inputs", ok["message"])
        none = kit.check("n", self.params(), [], [])
        self.assertFalse(none["ok"])
        self.assertIn("no input files", none["message"])
        # the input parameter is the kit's input_param, not an unknown override
        other = kit.check("n", self.params(input_param="my_files"), self.refs("signal"), self.refs("dio", "cosmics"))
        self.assertTrue(other["ok"] or "environment" in other["message"], other)
        # a root:// uri is kept as is (matched by its basename) and is not looked up on disk
        r = kit.check("n", self.params(), [], [{"name": "a", "uri": "root://h//p/a.signal.root", "kind": "root"}] + self.refs("dio", "cosmics"))
        self.assertTrue(r["ok"] or "environment" in r["message"], r)

    def test_cli_args_pass_inputs_param(self):
        from mu2estat import kit
        job = {"name": "x", "files": self.refs("signal"), "inputs": self.refs("dio"), "params": self.params()}
        args = kit._cli_args(job, "/o")[0]
        self.assertIn(f"hist_files={self.files['signal']},{self.files['dio']}", args)
        self.assertIn("inputs_param=hist_files", args)
        job["params"]["input_param"] = "my_files"
        args = kit._cli_args(job, "/o")[0]
        self.assertIn("inputs_param=my_files", args)
        job["params"] = {"builder": "examples/toy_builder.py", "input_param": "my_files"}
        self.assertFalse([a for a in kit._cli_args(job, "/o")[0] if a.startswith("inputs_param")])      # other builders: unchanged

    def test_describe_knows_input_param(self):
        d = self.call("describe", {"params": self.params()})
        self.assertIn("hist_files", [k["key"] for k in d["builder_knobs"]["knobs"]])

    @unittest.skipUnless(HAVE_COMBINE, "needs a Combine environment")
    def test_submit_real_job_with_inputs(self):
        from mu2estat import kit
        name = "cfgi.sens"
        params = self.params(task="limits", timeout_s=600, **{"scale.cosmics": 1.2, "npot.dio": 1e11})
        r = self.call("submit", {"name": name, "params": params, "files": self.refs("signal"), "inputs": self.refs("dio", "cosmics")})
        self.assertEqual(r, {"handle": name})
        t0 = time.time()
        while time.time() - t0 < 300:
            s = self.call("status", {"handle": name})
            if s["state"] != "working":
                break
            time.sleep(1)
        self.assertEqual(s["state"], "completed", s)
        res = self.call("results", {"handle": name})
        self.assertGreater(res["metrics"]["limit_exp_0"], 0)
        self.assertTrue(kit._job_dir(name))

    @unittest.skipUnless(HAVE_COMBINE, "needs a Combine environment")
    def test_mcp_module_builder_and_dotted_keys(self):
        from mu2estat import mcp_server
        cfg = cfg_inputs()
        cfg["hist_dir"] = self.dir
        for s in cfg["samples"]:
            s["files"] = [os.path.basename(self.files[s["name"]])]
            del s["input"]
        path = os.path.join(self.tmp, "files_cfg.json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        out = os.path.join(self.tmp, "mcp_model")
        b = self.call("build_model", {"builder": MODULE, "params": {"config": path, "scale.cosmics": 1.5, "enable.signal": True},
                                      "out_dir": out})
        self.assertEqual(b["status"], "success", b)
        with open(os.path.join(out, "config_builder.json")) as f:
            self.assertEqual(json.load(f)["overrides"]["scale.cosmics"], 1.5)
        out2 = os.path.join(self.tmp, "mcp_run")
        r = self.call("run_task", {"task": "limits", "builder": MODULE, "build_params": {"config": path, "scale.cosmics": 1.5},
                                   "out_dir": out2, "timeout": 600})
        self.assertEqual(r["status"], "success", r)
        # inputs through the build params of run_task
        cfg2 = cfg_inputs()
        path2 = os.path.join(self.tmp, "inputs_cfg.json")
        with open(path2, "w") as f:
            json.dump(cfg2, f)
        out3 = os.path.join(self.tmp, "mcp_in")
        b = self.call("build_model", {"builder": MODULE, "out_dir": out3,
                                      "params": {"config": path2, "hist_files": ",".join(self.files[n] for n in ("signal", "dio", "cosmics"))}})
        self.assertEqual(b["status"], "success", b)

    def test_mcp_builder_resolution_errors(self):
        from mu2estat import mcp_server
        for builder in ("no.such.module", "/no/such/builder.py", ""):
            r = mcp_server.build_model(builder, {}, os.path.join(self.tmp, "x" + str(abs(hash(builder)))))
            self.assertEqual(r["status"], "error")
            self.assertIn("not found" if builder else "required", r["message"])
            r = mcp_server.run_task("limits", builder=builder or None, out_dir=os.path.join(self.tmp, "y" + str(abs(hash(builder)))))
            self.assertEqual(r["status"], "error")
        ref, err = mcp_server._builder_arg(MODULE)
        self.assertEqual((ref, err), (MODULE, None))
        ref, err = mcp_server._builder_arg(os.path.join(ROOT_DIR, "examples", "toy_builder.py"))
        self.assertIsNone(err)
        self.assertTrue(os.path.isabs(ref))


if __name__ == "__main__":
    unittest.main()
