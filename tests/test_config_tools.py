"""Discovery and validation of config_builder configs: describe_config, the CLI commands, the MCP tools and the kit.

Run: python -m unittest tests.test_config_tools   (in the Combine environment; the MCP/kit parts need fastmcp). No ROOT
files are read."""

import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)

try:
    import fastmcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False

from mu2estat import config_builder as cb, kit, mcp_server  # noqa: E402

EXAMPLE = os.path.join(ROOT_DIR, "examples", "config_builder_example.json")
MODULE = "mu2estat.config_builder"


def example():
    with open(EXAMPLE) as f:
        return json.load(f)


def keys(d):
    return [k["key"] for k in d["knobs"]]


def call(tool, args):
    from fastmcp import Client

    async def go():
        async with Client(mcp_server.make_server()) as c:
            r = await c.call_tool(tool, args, raise_on_error=False)
            if r.is_error:
                return {"__error__": " ".join(getattr(x, "text", "") for x in r.content)}
            return r.structured_content
    return asyncio.run(go())


class TestDescribeConfig(unittest.TestCase):
    def test_example(self):
        d = cb.describe_config(EXAMPLE)
        json.dumps(d)                                             # JSON-serializable
        self.assertEqual(d["problems"], [])
        self.assertEqual(d["name"], "example_search")
        self.assertEqual([s["name"] for s in d["samples"]], ["signal", "dio", "cosmics", "rpc"])
        sig, cos, rpc = d["samples"][0], d["samples"][2], d["samples"][3]
        self.assertTrue(sig["signal"])
        self.assertEqual(cos["normalization"], "livetime")
        self.assertEqual(cos["numbers"], {"exposure": 1.0e6})
        self.assertEqual(cos["files_mode"], "parts")
        self.assertEqual(sig["files_mode"], "pooled")
        self.assertFalse(rpc["enabled"])
        self.assertEqual([c["name"] for c in d["channels"]], ["sr", "cr"])
        self.assertEqual(d["channels"][0]["window"], [100.0, 106.0])
        self.assertTrue(d["channels"][1]["fixed_window"])
        self.assertEqual([x["name"] for x in d["uncertainties"]["lnN"]], ["cosmics_norm", "rpc_norm", "signal_eff"])
        by = {k["key"]: k for k in d["knobs"]}
        self.assertEqual(by["exposure.cosmics"]["value"], 1.0e6)
        self.assertEqual(by["rate.dio"]["value"], 3.0e-3)
        self.assertEqual(by["lnN.cosmics_norm"]["value"], 1.3)
        self.assertEqual(by["enable.rpc"]["value"], False)
        self.assertEqual(by["window_lo.sr"]["value"], 100.0)
        self.assertEqual(by["enable.rpc"]["type"], "bool")
        self.assertEqual(by["hist_dir"]["type"], "str")
        for k in d["knobs"]:
            self.assertEqual({"key", "type", "value", "meaning", "touches"} - set(k), set())
        # knobs that make no sense are not listed
        for bad in ("exposure.dio", "npot.cosmics", "rate.cosmics", "expected.dio", "exposure.signal"):
            self.assertNotIn(bad, by)

    def test_every_knob_is_accepted_by_the_validator(self):
        cfg = example()
        for k in cb.describe_config(cfg)["knobs"]:
            v = k["value"]
            v = {"bool": "1", "str": "x"}.get(k["type"]) if v is None or k["type"] != "float" else v
            if k.get("choices"):
                v = k["choices"][-1]
            if v is None:
                v = 1.0 if k["key"] != "bin_width" else 0.5
            cb.validate(cfg, {k["key"]: v})

    def test_disabled_sample_still_has_knobs(self):
        by = {k["key"]: k for k in cb.describe_config(example())["knobs"]}
        self.assertIn("npot.rpc", by)
        self.assertIn("scale.rpc", by)

    def test_expected_sample(self):
        cfg = example()
        cfg["samples"][1]["normalization"] = {"method": "expected", "events": 12.5}
        d = cb.describe_config(cfg)
        ks = keys(d)
        self.assertIn("expected.dio", ks)
        self.assertNotIn("npot.dio", ks)
        self.assertNotIn("rate.dio", ks)
        self.assertEqual(d["samples"][1]["numbers"], {"events": 12.5})
        cb.validate(cfg, {"expected.dio": 20})

    def test_no_signal_no_livetime(self):
        cfg = example()
        cfg["samples"][0]["signal"] = False
        cfg["samples"][2]["normalization"] = {"method": "ngen", "npot": 1.0, "rate": 1.0}
        ks = keys(cb.describe_config(cfg))
        self.assertNotIn("signal_scale", ks)
        self.assertNotIn("livetime_scale", ks)

    def test_fixed_window_only(self):
        cfg = example()
        cfg["channels"] = [cfg["channels"][1]]
        cfg["samples"] = [s for s in cfg["samples"] if s["name"] != "signal"]
        cfg["uncertainties"] = {"lnN": [], "mc_stats": {"enabled": True, "auto": False}}
        cfg.pop("rate_params", None)
        d = cb.describe_config(cfg)
        self.assertEqual(d["problems"], [])
        ks = keys(d)
        self.assertIn("window_lo.cr", ks)
        self.assertNotIn("window_lo", ks)                          # no channel it would apply to
        self.assertTrue({k["key"]: k for k in d["knobs"]}["mc_stats"]["value"])

    def test_multi_channel_global_window_lists_free_channels(self):
        cfg = example()
        cfg["channels"].append(copy.deepcopy(cfg["channels"][0]))
        cfg["channels"][2].update(name="sr2", hist="trk_41/obs")
        cfg["channels"][2]["observable"]["name"] = "p_sr2"
        d = cb.describe_config(cfg)
        self.assertEqual(d["problems"], [])
        by = {k["key"]: k for k in d["knobs"]}
        self.assertIn("window_hi.sr2", by)
        self.assertIn("sr", by["window_lo"]["touches"])
        self.assertIn("sr2", by["window_lo"]["touches"])
        self.assertNotIn("cr", by["window_lo"]["touches"])

    def test_asymmetric_lnN(self):
        cfg = example()
        cfg["uncertainties"]["lnN"][0] = {"name": "cosmics_norm", "up": 1.4, "down": 0.8, "processes": ["cosmics"]}
        k = {k["key"]: k for k in cb.describe_config(cfg)["knobs"]}["lnN.cosmics_norm"]
        self.assertIsNone(k["value"])
        self.assertEqual(k["current"], {"up": 1.4, "down": 0.8})

    def test_invalid_config_reports_problems(self):
        cfg = example()
        cfg["channels"][0]["observable"]["lowedge"] = 1
        d = cb.describe_config(cfg)
        self.assertTrue(any("channels[sr].observable.lowedge" in p for p in d["problems"]), d["problems"])
        self.assertEqual(d["knobs"], [])
        self.assertEqual(cb.describe_config("/no/such/file.json")["problems"][0][:15], "cannot read con")

    def test_validate_report(self):
        self.assertTrue(cb.validate_report(EXAMPLE, {"scale.cosmics": 1.2})["ok"])
        r = cb.validate_report(EXAMPLE, {"exposure.dio": 1})
        self.assertFalse(r["ok"])
        self.assertIn("exposure.dio", r["problems"][0])
        cfg = example()
        cfg["samples"][0]["bogus"] = 1
        r = cb.validate_report(cfg)
        self.assertFalse(r["ok"])
        self.assertIn("samples[signal].bogus", r["problems"][0])


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        env = dict(os.environ, PYTHONPATH=ROOT_DIR)
        return subprocess.run([sys.executable, "-m", "mu2estat", *args], capture_output=True, text=True, env=env, timeout=120)

    def test_describe_config(self):
        r = self.run_cli("describe-config", EXAMPLE)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["name"], "example_search")
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "sub", "d.json")
            self.assertEqual(self.run_cli("describe-config", EXAMPLE, "--json", out).returncode, 0)
            with open(out) as f:
                self.assertIn("knobs", json.load(f))
            bad = os.path.join(d, "bad.json")
            with open(bad, "w") as f:
                json.dump({"schema": cb.SCHEMA}, f)
            r = self.run_cli("describe-config", bad)
            self.assertEqual(r.returncode, 1)
            self.assertIn("PROBLEM", r.stderr)

    def test_validate_config(self):
        self.assertEqual(self.run_cli("validate-config", EXAMPLE, "scale.cosmics=1.2", "enable.rpc=1").returncode, 0)
        r = self.run_cli("validate-config", EXAMPLE, "scale.nosuch=2")
        self.assertEqual(r.returncode, 1)
        self.assertIn("scale.nosuch", r.stderr)
        self.assertEqual(self.run_cli("validate-config", EXAMPLE, "novalue").returncode, 2)
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "v.json")
            r = self.run_cli("validate-config", EXAMPLE, "exposure.dio=3", "--json", out)
            self.assertEqual(r.returncode, 1)
            with open(out) as f:
                rep = json.load(f)
            self.assertFalse(rep["ok"])
            self.assertIn("exposure.dio", rep["problems"][0])


@unittest.skipUnless(HAVE_MCP, "needs fastmcp")
class TestMcpTools(unittest.TestCase):
    def test_describe_config(self):
        d = call("describe_config", {"config": EXAMPLE})
        self.assertEqual(d["problems"], [])
        self.assertIn("exposure.cosmics", keys(d))

    def test_validate_config(self):
        self.assertTrue(call("validate_config", {"config": EXAMPLE, "overrides": {"scale.cosmics": 1.2, "enable.rpc": True}})["ok"])
        self.assertTrue(call("validate_config", {"config": EXAMPLE})["ok"])
        r = call("validate_config", {"config": EXAMPLE, "overrides": {"lnN.nope": 1.1}})
        self.assertFalse(r["ok"])
        self.assertIn("lnN.nope", r["message"])

    def test_schema_from_code(self):
        from fastmcp import Client

        async def go():
            async with Client(mcp_server.make_server()) as c:
                return {t.name: t.inputSchema for t in await c.list_tools()}
        sch = asyncio.run(go())
        self.assertEqual(sch["describe_config"]["required"], ["config"])
        self.assertIn("overrides", sch["validate_config"]["properties"])


@unittest.skipUnless(HAVE_MCP, "needs fastmcp")
class TestKitConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mu2estat_cfgkit_")
        cls._old = os.environ.get("MU2ESTAT_KIT_STATE_DIR")
        os.environ["MU2ESTAT_KIT_STATE_DIR"] = os.path.join(cls.tmp, "state")

    @classmethod
    def tearDownClass(cls):
        if cls._old is None:
            os.environ.pop("MU2ESTAT_KIT_STATE_DIR", None)
        else:
            os.environ["MU2ESTAT_KIT_STATE_DIR"] = cls._old
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def params(self, **extra):
        return dict({"builder": MODULE, "config": EXAMPLE}, **extra)

    def test_dotted_keys_route_to_builder(self):
        task, builder, _, tp, bp, _ = kit.split_params(self.params(**{"scale.cosmics": 1.2, "cl": 0.95, "lnN.signal_eff": 1.1}))
        self.assertEqual(builder, MODULE)                           # a module name is not turned into a path
        self.assertEqual(tp, {"cl": 0.95})
        self.assertEqual(bp, {"config": EXAMPLE, "scale.cosmics": 1.2, "lnN.signal_eff": 1.1})
        job = {"name": "x", "files": [], "inputs": [], "params": self.params(**{"scale.cosmics": 1.2})}
        args = kit._cli_args(job, "/o")[0]
        self.assertIn("scale.cosmics=1.2", args)
        self.assertEqual(args[args.index("--builder") + 1], MODULE)

    def test_check_good_and_bad(self):
        # a good request passes the config checks (the environment check may still fail in a non-Combine env)
        r = call("check", {"name": "n", "params": self.params(**{"scale.cosmics": 1.2, "exposure.cosmics": 2e6}), "files": [], "inputs": []})
        if not r["ok"]:
            self.assertIn("environment", r["message"])
        r = call("check", {"name": "n", "params": self.params(**{"scale.nosuch": 1.2}), "files": [], "inputs": []})
        self.assertFalse(r["ok"])
        self.assertIn("scale.nosuch", r["message"])
        r = call("check", {"name": "n", "params": self.params(**{"exposure.dio": 1}), "files": [], "inputs": []})
        self.assertFalse(r["ok"])
        self.assertIn("exposure.dio", r["message"])
        r = call("check", {"name": "n", "params": {"builder": MODULE, "config": "/no/cfg.json"}, "files": [], "inputs": []})
        self.assertFalse(r["ok"])
        self.assertIn("does not exist", r["message"])
        r = call("check", {"name": "n", "params": {"builder": MODULE}, "files": [], "inputs": []})
        self.assertFalse(r["ok"])
        self.assertIn("no config", r["message"])
        r = call("check", {"name": "n", "params": {"builder": "no.such.module"}, "files": [], "inputs": []})
        self.assertFalse(r["ok"])

    def test_check_reports_config_problems_via_kit(self):
        cfg = example()
        cfg["channels"][0]["observable"]["lowedge"] = 1
        path = os.path.join(self.tmp, "bad.json")
        with open(path, "w") as f:
            json.dump(cfg, f)
        r = kit.check("n", {"builder": MODULE, "config": path})
        self.assertFalse(r["ok"])
        self.assertIn("channels[sr].observable.lowedge", r["message"])

    def test_describe_lists_knobs(self):
        d = call("describe", {})
        self.assertEqual(set(d), {"params", "metrics", "accepts_lists"})            # unchanged without a step
        d = call("describe", {"params": self.params()})
        self.assertEqual({"params", "metrics", "accepts_lists", "builder_knobs"}, set(d))
        self.assertIn("scale.cosmics", [k["key"] for k in d["builder_knobs"]["knobs"]])
        self.assertEqual(d["builder_knobs"]["problems"], [])
        # other builders: unchanged
        self.assertEqual(set(call("describe", {"params": {"builder": "examples/toy_builder.py"}})), {"params", "metrics", "accepts_lists"})
        # config inside build_params
        d = call("describe", {"params": {"builder": MODULE, "build_params": f"config={EXAMPLE}"}})
        self.assertIn("builder_knobs", d)


if __name__ == "__main__":
    unittest.main()
