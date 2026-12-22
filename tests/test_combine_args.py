"""Extra Combine arguments (extra_args / combine_args / --combine-args): python -m unittest tests.test_combine_args

Combine is replaced by a stub that records the command line, so no fit is run."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)

from mu2estat import cli, runner  # noqa: E402
from mu2estat.studies import _common  # noqa: E402
from mu2estat.tasks import TASKS, ParamError, merge_combine_args, run_task  # noqa: E402


class FakeRun:
    """Stands in for runner.run_combine: records (method, args); returns a failed result (the study reports an error)."""

    def __init__(self):
        self.calls = []

    def __call__(self, workspace, method, args=(), name="x", workdir=".", timeout=300, log_path=None):
        self.calls.append((method, [str(a) for a in args]))
        return runner.CombineResult(command=["combine", "-M", method] + [str(a) for a in args], returncode=1,
                                    log_path=os.path.join(workdir, "fake.log"), error="stub")


def fake_info(*a, **k):
    return _common.ModelInfo(card="/nonexistent/card.root", directory="/nonexistent", is_workspace=True, pois={"r": (0., 20.)})


class TestCombineArgs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mu2estat_cargs_", dir=os.environ.get("MU2ESTAT_TEST_DIR"))
        self.fake = FakeRun()
        self.patches = [mock.patch.object(runner, "run_combine", self.fake),
                        mock.patch.object(_common, "resolve_model", fake_info)]
        for mod in ("limits", "significance", "bias_test"):
            self.patches.append(mock.patch(f"mu2estat.studies.{mod}.resolve_model", fake_info))
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_limits_args_after_defaults(self):
        r = run_task("limits", "x", os.path.join(self.tmp, "a"), {"extra_args": "--noFitAsimov --rAbsAcc 0.001 --rRelAcc 0.001"})
        method, args = self.fake.calls[0]
        self.assertEqual(method, "AsymptoticLimits")
        self.assertEqual(args[-5:], ["--noFitAsimov", "--rAbsAcc", "0.001", "--rRelAcc", "0.001"])
        self.assertEqual(args.count("--rAbsAcc"), 1)        # Combine rejects repeated options: the default is replaced
        with open(os.path.join(self.tmp, "a", "result.json")) as f:     # recorded in result.json (also when the fit failed)
            self.assertEqual(json.load(f)["metadata"]["extra_args"], "--noFitAsimov --rAbsAcc 0.001 --rRelAcc 0.001")
        self.assertEqual(r["status"], "error")

    def test_defaults_unchanged_without_extra(self):
        run_task("limits", "x", os.path.join(self.tmp, "b"))
        run_task("limits", "x", os.path.join(self.tmp, "c"), {"extra_args": ""})
        self.assertEqual(self.fake.calls[0], self.fake.calls[1])
        self.assertEqual(self.fake.calls[0][1].count("--rAbsAcc"), 1)

    def test_alias_and_quoting(self):
        run_task("significance", "x", os.path.join(self.tmp, "d"), {"combine_args": "--freezeParameters 'a,b' --X-rtd FOO=1"})
        method, args = self.fake.calls[0]
        self.assertEqual(method, "Significance")
        self.assertEqual(args[-4:], ["--freezeParameters", "a,b", "--X-rtd", "FOO=1"])
        run_task("significance", "x", os.path.join(self.tmp, "e"), {"extra_args": "--a", "combine_args": "--b"})
        self.assertEqual(self.fake.calls[1][1][-2:], ["--a", "--b"])

    def test_apply_extra(self):
        base = ["--cl", "0.9", "--cminDefaultMinimizerStrategy=0", "--rMin", "-5", "--X-rtd", "A=1", "--freezeParameters", "yieldScale",
                "-t", "-1"]
        out = _common.apply_extra(base, ["--cminDefaultMinimizerStrategy=1", "--rMin", "0", "--X-rtd", "B=1",
                                         "--freezeParameters", "a,yieldScale", "--noFitAsimov"])
        self.assertEqual(out, ["--cl", "0.9", "--X-rtd", "A=1", "--freezeParameters", "yieldScale,a", "-t", "-1",
                               "--cminDefaultMinimizerStrategy=1", "--rMin", "0", "--X-rtd", "B=1", "--noFitAsimov"])
        self.assertEqual(_common.apply_extra(base, []), base)
        self.assertEqual(_common.apply_extra(["--a", "1"], ["--b"]), ["--a", "1", "--b"])

    def test_freeze_is_merged_not_replaced(self):
        run_task("limits", "x", os.path.join(self.tmp, "m"), {"extra_args": "--freezeParameters foo"})
        args = self.fake.calls[0][1]
        self.assertEqual(args[args.index("--freezeParameters") + 1], "foo")
        run_task("limits", "x", os.path.join(self.tmp, "m2"), {"freeze": "bar", "extra_args": "--freezeParameters foo"})
        a = self.fake.calls[1][1]
        self.assertEqual(a.count("--freezeParameters"), 1)
        self.assertEqual(a[a.index("--freezeParameters") + 1], "bar,foo")

    def test_bias_test_both_calls(self):
        with mock.patch.object(runner, "count_toys", return_value=0):
            run_task("bias_test", "x", os.path.join(self.tmp, "f"), {"extra_args": "--noFitAsimov", "gen_args": "--g", "fit_args": "--f"})
        gen = self.fake.calls[0]
        self.assertEqual(gen[0], "GenerateOnly")
        self.assertEqual(gen[1][-2:], ["--g", "--noFitAsimov"])
        # the generation fails in the stub, so the fit is not reached: check the signature instead
        self.assertIn("extra_args", [p.name for p in TASKS["bias_test"].params])

    def test_bad_quoting_and_merge(self):
        r = run_task("limits", "x", os.path.join(self.tmp, "g"), {"combine_args": "--x 'oops"})
        self.assertEqual(r["status"], "error")
        self.assertIn("combine_args", r["message"])
        self.assertEqual(merge_combine_args("--a 1", ["--b", "two words"]), "--a 1 --b 'two words'")

    def test_every_task_accepts_it(self):
        for name, spec in TASKS.items():
            if not spec.uses_combine:                      # compare_models reads files only
                self.assertIsNone(spec.param("extra_args"), name)
                continue
            self.assertIsNotNone(spec.param("extra_args"), name)
            self.assertEqual(spec.prepare({"combine_args": "--x 1"})["extra_args"], "--x 1")
            self.assertIn("combine_args", spec.input_schema()["properties"])

    def test_cli_option(self):
        out = os.path.join(self.tmp, "h")
        with mock.patch.object(cli, "run_task", return_value={"status": "success", "message": "", "files": [], "metadata": {}}) as rt:
            cli.main(["run", "limits", "--model", "x", "--out", out, "--param", "extra_args=--a 1",
                      "--combine-args", "--b 2", "--combine-args", "--c 'd e'"])
        self.assertEqual(rt.call_args[0][3]["extra_args"], "--a 1 --b 2 --c 'd e'")


if __name__ == "__main__":
    unittest.main()
