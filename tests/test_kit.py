"""Mu2eBO contract-kit tests (statkit): python -m unittest tests.test_kit   (in the Combine environment; needs fastmcp).

The tools are driven in-process through the fastmcp Client. The end-to-end tests need Combine (skipped otherwise).
If $MU2ESTAT_TEST_MU2EBO names a Mu2eBO checkout, the replies are also run through its contract parsers (read-only import).
"""

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)

try:
    import fastmcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False

from mu2estat import kit, mcp_server  # noqa: E402

TOY = os.path.join(ROOT_DIR, "examples", "toy_builder.py")
HAVE_COMBINE = shutil.which("combine") is not None and shutil.which("text2workspace.py") is not None
MU2EBO = os.environ.get("MU2ESTAT_TEST_MU2EBO")

SLOW_BUILDER = '''import time
def build(outdir, **params):
    time.sleep(120)
'''


def call(tool, args, raises=False):
    """The structured reply of a tool, or the error text of a refused call (raises=False)."""
    from fastmcp import Client

    async def go():
        async with Client(mcp_server.make_server()) as c:
            r = await c.call_tool(tool, args, raise_on_error=False)
            if r.is_error:
                return {"__error__": " ".join(getattr(x, "text", "") for x in r.content)}
            return r.structured_content
    return asyncio.run(go())


def wait_state(handle, want=("completed", "failed", "cancelled"), timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = call("status", {"handle": handle})
        if s["state"] in want:
            return s
        time.sleep(1)
    raise AssertionError(f"{handle} still {s}")


@unittest.skipUnless(HAVE_MCP, "needs fastmcp")
class TestKit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mu2estat_kit_", dir=os.environ.get("MU2ESTAT_TEST_DIR"))
        cls._old = os.environ.get("MU2ESTAT_KIT_STATE_DIR")
        os.environ["MU2ESTAT_KIT_STATE_DIR"] = os.path.join(cls.tmp, "state")

    @classmethod
    def tearDownClass(cls):
        if cls._old is None:
            os.environ.pop("MU2ESTAT_KIT_STATE_DIR", None)
        else:
            os.environ["MU2ESTAT_KIT_STATE_DIR"] = cls._old
        if not os.environ.get("MU2ESTAT_TEST_DIR"):
            shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_describe(self):
        d = call("describe", {})
        self.assertEqual(set(d), {"params", "metrics", "accepts_lists"})
        self.assertFalse(d["accepts_lists"])
        self.assertIn("limit_exp_0", d["metrics"])
        for p in ("task", "builder", "cl", "window_lo" if False else "timeout_s"):
            self.assertIn(p, d["params"])

    def test_param_routing_and_input_files(self):
        files = [{"name": "a.root", "uri": "file:///data/a%20b.root", "kind": "root"}]
        inputs = [{"name": "c.root", "uri": "root://host//pnfs/c.root", "kind": "root"}]
        job = {"name": "x", "files": files, "inputs": inputs,
               "params": {"builder": TOY, "task": "livetime_scan", "cl": 0.95, "window_lo": 97.0, "build_params": "a=1;b=2", "jobs": 2}}
        args, cores = kit._cli_args(job, "/o")
        self.assertEqual(cores, 2)
        self.assertEqual(args[:2], ["run", "livetime_scan"])
        self.assertIn("cl=0.95", args)
        self.assertIn("window_lo=97.0", args)
        self.assertIn("a=1", args)
        self.assertIn("hist_files=/data/a b.root,root://host//pnfs/c.root", args)
        job["params"]["input_param"] = "my_files"
        self.assertIn("my_files=/data/a b.root,root://host//pnfs/c.root", kit._cli_args(job, "/o")[0])
        with self.assertRaises(ValueError):
            kit.split_params({"task": "nope", "builder": TOY})
        with self.assertRaises(ValueError):
            kit.split_params({"task": "limits"})
        with self.assertRaises(ValueError):
            kit.split_params({"builder": TOY, "cl": 7})        # task parameter out of range

    def test_combine_args_routing(self):
        """combine_args is declared: it goes to the task (as extra_args), never to the builder."""
        task, _, _, tp, bp, _ = kit.split_params({"builder": TOY, "task": "limits", "combine_args": "--noFitAsimov --rAbsAcc 0.001"})
        self.assertEqual(tp, {"combine_args": "--noFitAsimov --rAbsAcc 0.001"})
        self.assertNotIn("combine_args", bp)
        job = {"name": "x", "files": [], "inputs": [], "params": {"builder": TOY, "task": "significance",
                                                                  "combine_args": "--freezeParameters a,b"}}
        self.assertIn("combine_args=--freezeParameters a,b", kit._cli_args(job, "/o")[0])
        self.assertIn("combine_args", kit.describe()["params"])
        with self.assertRaises(ValueError):
            kit.split_params({"builder": TOY, "combine_args": "--bad 'unterminated"})

    def test_significance_exp_is_a_significance_metric(self):
        self.assertIn("significance_exp", kit.describe()["metrics"])
        self.assertIn("significance_exp", kit.TASKS["significance"].metrics)
        self.assertNotIn("significance_exp", kit.TASKS["limits"].metrics)

    def test_check(self):
        r = call("check", {"name": "n", "params": {"builder": "/no/such.py"}, "files": [], "inputs": []})
        self.assertFalse(r["ok"])
        self.assertIn("builder", r["message"])
        r = call("check", {"name": "n", "params": {"builder": TOY, "task": "zzz"}, "files": [], "inputs": []})
        self.assertFalse(r["ok"])
        r = call("check", {"name": "n", "params": {"builder": TOY}, "files": [{"name": "m", "uri": "file:///no/m.root", "kind": "root"}],
                           "inputs": []})
        self.assertFalse(r["ok"])
        self.assertIn("not found", r["message"])
        if HAVE_COMBINE:
            r = call("check", {"name": "n", "params": {"builder": TOY, "cl": 0.9, "signal_scale": 2}, "files": [], "inputs": []})
            self.assertTrue(r["ok"], r)

    def test_refused_submits_and_unknown_handle(self):
        self.assertIn("__error__", call("submit", {"name": "bad", "params": {"task": "nope", "builder": TOY}, "files": [], "inputs": []}))
        self.assertIn("__error__", call("status", {"handle": "never"}))
        self.assertIn("__error__", call("results", {"handle": "never"}))

    @unittest.skipUnless(HAVE_COMBINE, "needs a Combine environment")
    def test_submit_status_results(self):
        name = "cfg0.sens"
        params = {"builder": TOY, "task": "limits", "cl": 0.9, "signal_scale": 2.0, "timeout_s": 600}
        r = call("submit", {"name": name, "params": params, "files": [], "inputs": []})
        self.assertEqual(r, {"handle": name})
        self.assertEqual(call("submit", {"name": name, "params": params, "files": [], "inputs": []}), {"handle": name})
        self.assertIn("__error__", call("submit", {"name": name, "params": dict(params, cl=0.8), "files": [], "inputs": []}))
        self.assertIn("__error__", call("results", {"handle": name}) if call("status", {"handle": name})["state"] != "completed"
                      else {"__error__": "done already"})
        s = wait_state(name)
        self.assertEqual(s["state"], "completed", s)
        self.assertIsInstance(s["poll_ms"], int)
        self.assertIsNone(s["progress"])
        res = call("results", {"handle": name})       # a second server process object: state is read from disk
        self.assertEqual(set(res["metrics"]), {"limit_obs", "limit_exp_m2", "limit_exp_m1", "limit_exp_0", "limit_exp_p1", "limit_exp_p2"}
                         & set(res["metrics"]))
        self.assertGreater(res["metrics"]["limit_exp_0"], 0)
        self.assertTrue(res["files"])
        for f in res["files"]:
            self.assertTrue(f["uri"].startswith("file://") and os.path.isfile(f["uri"][len("file://"):]), f)
        self.assertEqual(res["metadata"]["task"], "limits")
        if MU2EBO:
            self._check_with_contract(name, s, res)

    @unittest.skipUnless(HAVE_COMBINE, "needs a Combine environment")
    def test_significance_step_metrics(self):
        """A `task: significance` step returns significance_exp as a metric; combine_args is recorded."""
        name = "cfg0.sig"
        params = {"builder": TOY, "task": "significance", "signal_strength": 5, "combine_args": "--cminDefaultMinimizerStrategy=0",
                  "timeout_s": 600}
        self.assertEqual(call("submit", {"name": name, "params": params, "files": [], "inputs": []}), {"handle": name})
        s = wait_state(name)
        self.assertEqual(s["state"], "completed", s)
        res = call("results", {"handle": name})
        self.assertGreater(res["metrics"]["significance_exp"], 1.)
        self.assertIn("pvalue_exp", res["metrics"])
        self.assertEqual(res["metadata"]["extra_args"], "--cminDefaultMinimizerStrategy=0")

    def _check_with_contract(self, name, st, res):
        sys.path.insert(0, os.path.join(MU2EBO, "core"))
        try:
            import contract
        except ImportError as e:
            self.skipTest(f"cannot import Mu2eBO's core/contract.py: {e}")
        self.assertEqual(contract.parse_submit({"handle": name}, "statkit", name), name)
        self.assertEqual(contract.parse_status(st, "statkit").state, "completed")
        parsed = contract.parse_results(res, "statkit")
        self.assertGreater(parsed.metrics["limit_exp_0"], 0)
        self.assertEqual(len(parsed.files), len(res["files"]))
        ok, _ = contract.parse_check(call("check", {"name": name, "params": {"builder": TOY}, "files": [], "inputs": []}), "statkit")
        self.assertTrue(ok)
        d = contract.parse_describe(call("describe", {}), "statkit")
        self.assertIn("limit_exp_0", d.metrics)
        self.assertEqual(contract.parse_cancel(call("cancel", {"handle": name}), "statkit"), "completed")

    @unittest.skipUnless(HAVE_COMBINE, "needs a Combine environment")
    def test_cancel(self):
        slow = os.path.join(self.tmp, "slow_builder.py")
        with open(slow, "w") as f:
            f.write(SLOW_BUILDER)
        name = "cfg1.slow"
        call("submit", {"name": name, "params": {"builder": slow}, "files": [], "inputs": []})
        t0 = time.time()
        while time.time() - t0 < 60:
            job = json.load(open(os.path.join(kit._job_dir(name), "job.json")))
            if job.get("pid"):
                break
            time.sleep(0.5)
        self.assertTrue(job.get("pid"), "the job never started")
        self.assertEqual(call("status", {"handle": name})["state"], "working")
        self.assertEqual(call("cancel", {"handle": name}), {"state": "cancelled"})
        self.assertEqual(call("status", {"handle": name})["state"], "cancelled")
        self.assertIn("__error__", call("results", {"handle": name}))
        time.sleep(1)
        self.assertFalse(kit._alive(job, name), "the process group should be killed")


if __name__ == "__main__":
    unittest.main()
