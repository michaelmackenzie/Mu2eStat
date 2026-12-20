"""MCP server tests: python -m unittest tests.test_mcp_server   (in the Combine environment; needs fastmcp)."""

import asyncio
import os
import shutil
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

from mu2estat import mcp_server  # noqa: E402
from mu2estat.tasks import TASKS  # noqa: E402

TOY = os.path.join(ROOT_DIR, "examples", "toy_builder.py")
HAVE_COMBINE = shutil.which("combine") is not None and shutil.which("text2workspace.py") is not None


def call(tool, args):
    from fastmcp import Client

    async def go():
        async with Client(mcp_server.make_server()) as c:
            r = await c.call_tool(tool, args, raise_on_error=False)
            return r.data if r.data is not None else r.structured_content
    return asyncio.run(go())


@unittest.skipUnless(HAVE_MCP, "needs fastmcp")
class TestMcpServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mu2estat_mcp_", dir=os.environ.get("MU2ESTAT_TEST_DIR"))

    @classmethod
    def tearDownClass(cls):
        if not os.environ.get("MU2ESTAT_TEST_DIR"):
            shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_tools_registered(self):
        from fastmcp import Client

        async def go():
            async with Client(mcp_server.make_server()) as c:
                return {t.name for t in await c.list_tools()}
        self.assertEqual(asyncio.run(go()), set(mcp_server.TOOL_NAMES))

    def test_list_and_describe(self):
        tasks = call("list_tasks", {})
        tasks = tasks["tasks"]
        self.assertEqual([t["name"] for t in tasks], list(TASKS))
        d = call("describe_task", {"name": "limits"})
        self.assertEqual(d["metrics"], list(TASKS["limits"].metrics))
        cl = next(p for p in d["parameters"] if p["name"] == "cl")
        self.assertEqual(cl["default"], 0.90)
        self.assertEqual(call("describe_task", {"name": "nope"})["status"], "error")

    def test_out_dir_policy(self):
        d = os.path.join(self.tmp, "occupied")
        os.makedirs(d)
        open(os.path.join(d, "x"), "w").close()
        r = mcp_server.run_task("limits", model=os.path.join(self.tmp), out_dir=d)
        self.assertEqual(r["status"], "error")
        self.assertIn("overwrite", r["message"])
        r = mcp_server.build_model(TOY, {}, d)
        self.assertEqual(r["status"], "error")
        self.assertIn("overwrite", r["message"])
        bad = mcp_server.run_task("limits", model=self.tmp, params={"cl": 2}, out_dir=os.path.join(self.tmp, "o2"))
        self.assertEqual(bad["status"], "error")

    @unittest.skipUnless(HAVE_COMBINE, "needs a Combine environment")
    def test_build_describe_run_and_overwrite(self):
        mdir = os.path.join(self.tmp, "model")
        b = call("build_model", {"builder": TOY, "params": {"signal_scale": 2}, "out_dir": mdir})
        self.assertEqual(b["status"], "success", b)
        m = call("describe_model", {"model_dir": mdir})
        self.assertIn("r", m["pois"])
        self.assertIn("sr", m["channels"])
        out = os.path.join(self.tmp, "limits")
        r = call("run_task", {"task": "limits", "model": mdir, "out_dir": out, "params": {"cl": 0.9}, "timeout": 300})
        self.assertEqual(r["status"], "success", r)
        self.assertGreater(r["metadata"]["limit_exp_0"], 0)
        again = call("run_task", {"task": "limits", "model": mdir, "out_dir": out})
        self.assertEqual(again["status"], "error")
        self.assertIn("overwrite", again["message"])
        # a timeout kills the subprocess and reports clearly
        t = call("run_task", {"task": "limits", "model": mdir, "out_dir": os.path.join(self.tmp, "to"), "timeout": 0.5})
        self.assertEqual(t["status"], "error")
        self.assertIn("timeout", t["message"])


if __name__ == "__main__":
    unittest.main()


class TestCoreBudget(unittest.TestCase):
    def test_budget_blocks_and_releases(self):
        from mu2estat.mcp_server import _CoreBudget
        b = _CoreBudget(4)
        self.assertEqual(b.acquire(3, 1), 3)
        self.assertEqual(b.acquire(2, 0.2), 0)      # would exceed 4: times out
        self.assertEqual(b.acquire(1, 1), 1)
        b.release(3)
        self.assertEqual(b.acquire(10, 0.2), 0)     # clamped to the cap (4) but 1 core is still in use
        b.release(1)
        self.assertEqual(b.acquire(10, 1), 4)       # clamped to the cap, runs alone
        b.release(4)
        self.assertEqual(b.used, 0)
