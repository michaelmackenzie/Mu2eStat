"""mu2estat.config_builder: schema, overrides and model building on synthetic Mu2eEvtAna files.

Run: python -m unittest tests.test_config_builder   (in the Combine environment; see AGENTS.md)."""

import array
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

from mu2estat import config_builder as cb  # noqa: E402

EXAMPLE = os.path.join(ROOT_DIR, "examples", "config_builder_example.json")
HAVE_COMBINE = shutil.which("combine") is not None and shutil.which("text2workspace.py") is not None
needs_combine = unittest.skipUnless(HAVE_COMBINE, "needs a Combine environment")
try:
    import ROOT  # noqa: F401
    HAVE_ROOT = True
except ImportError:
    HAVE_ROOT = False
needs_root = unittest.skipUnless(HAVE_ROOT, "needs ROOT")

NGEN = 1.0e6
LIVETIME = 2.0e5
NORM = dict(nntuple=100, nseen=100, nproc=100, proc_ok=1)


def example():
    with open(EXAMPLE) as f:
        return json.load(f)


def _fill(h, f):
    for i in range(1, h.GetNbinsX() + 1):
        v = f(h.GetBinCenter(i))
        h.SetBinContent(i, v)
        h.SetBinError(i, v ** 0.5)


def write_file(path, shape, norm):
    """A Mu2eEvtAna-like file: Ana/Hist/{trk_40,trk_50}/obs (70-120, 0.5 wide bins; set 40 = SR, 50 = CR), sys_40/obs_1,2
    and the Ana/data/Norm tree with the entries of `norm` (a dict of branch values)."""
    import ROOT
    f = ROOT.TFile(path, "RECREATE")
    f.mkdir("Ana").mkdir("Hist")
    for d in ("trk_40", "trk_50", "sys_40"):
        f.mkdir(f"Ana/Hist/{d}")
    f.mkdir("Ana/data")
    for d, names, k in (("trk_40", ("obs",), 1.), ("trk_50", ("obs",), 3.), ("sys_40", ("obs_1", "obs_2"), 1.)):
        f.cd(f"Ana/Hist/{d}")
        for n in names:
            h = ROOT.TH1D(n, "", 100, 70., 120.)
            h.Sumw2()
            up = {"obs": 1., "obs_1": 1.1, "obs_2": 0.9}[n]
            _fill(h, lambda x: k * up * shape(x))
            h.Write()
    f.cd("Ana/data")
    tree = ROOT.TTree("Norm", "Normalization information")
    ints = ["ngen", "nntuple", "nseen", "nproc", "proc_ok", "ngen_ok", "live_ok"]
    buf = {n: array.array("q", [0]) for n in ints}
    for n in ints:
        tree.Branch(n, buf[n], f"{n}/L")
    live = array.array("d", [0.])
    tree.Branch("livetime", live, "livetime/D")
    for n in ints:
        buf[n][0] = int(norm.get(n, 0))
    live[0] = float(norm.get("livetime", 0.))
    tree.Fill()
    tree.Write()
    f.Close()


SHAPES = {"signal": lambda x: 40. if 102. < x < 105. else 0.1,
          "dio": lambda x: 5. + 0.1 * (x - 70.),
          "cosmics": lambda x: 2.,
          "rpc": lambda x: 3.}


def write_all(d, **norm_overrides):
    """The four sample files of the example config in directory d. norm_overrides: {sample: dict} replacing Norm fields."""
    for name, ngen_ok, live_ok in (("signal", 1, 0), ("dio", 1, 0), ("cosmics", 0, 1), ("rpc", 1, 0)):
        norm = dict(NORM, ngen=NGEN if ngen_ok else 0, ngen_ok=ngen_ok, live_ok=live_ok,
                    livetime=LIVETIME if live_ok else 0.)
        norm.update(norm_overrides.get(name, {}))
        write_file(os.path.join(d, f"ConvAna.cnv_ana.{name}.root"), SHAPES[name], norm)


def integral(shape, lo, hi, k=1.):
    """The window integral of a synthetic file's histogram (50 bins/..., 0.5 MeV/c wide)."""
    return sum(k * shape(70. + 0.5 * (i + 0.5)) for i in range(100) if lo <= 70. + 0.5 * i < hi - 1e-9)


class SchemaTests(unittest.TestCase):
    def problems(self, mutate):
        cfg = example()
        mutate(cfg)
        return "\n".join(cb.validate_config(cfg))

    def test_example_is_valid(self):
        self.assertEqual(cb.validate_config(example()), [])
        self.assertEqual(cb.validate(EXAMPLE, {"scale.cosmics": "1.2", "enable.rpc": "1", "window_lo.sr": "101"})["name"],
                         "example_search")

    def test_unknown_key_names_the_path(self):
        p = self.problems(lambda c: c["channels"][0]["observable"].update(lowedge=1))
        self.assertIn("channels[sr].observable.lowedge: unknown key", p)
        p = self.problems(lambda c: c["samples"][1].update(sclae=2))
        self.assertIn("samples[dio].sclae: unknown key", p)
        p = self.problems(lambda c: c.update(bogus=1))
        self.assertIn("bogus: unknown key", p)

    def test_schema_version(self):
        self.assertIn("unsupported schema", self.problems(lambda c: c.update(schema="mu2estat.config_builder/9")))
        self.assertIn("schema: required key is missing", self.problems(lambda c: c.pop("schema")))

    def test_normalization_errors(self):
        p = self.problems(lambda c: c["samples"][1]["normalization"].update(method="average"))
        self.assertIn("samples[dio].normalization.method: unknown method 'average'", p)
        p = self.problems(lambda c: c["samples"][1]["normalization"].pop("rate"))
        self.assertIn("samples[dio].normalization.rate: required by method 'ngen'", p)
        p = self.problems(lambda c: c["samples"][2]["normalization"].update(npot=1e18))
        self.assertIn("samples[cosmics].normalization.npot: not used by method 'livetime'", p)
        p = self.problems(lambda c: c["samples"][1]["normalization"].update(rate=-1))
        self.assertIn("samples[dio].normalization.rate: must be positive", p)
        p = self.problems(lambda c: c["samples"][0].pop("normalization"))
        self.assertIn("samples[signal].normalization: required key is missing", p)

    def test_cross_references(self):
        p = self.problems(lambda c: c["channels"][0]["processes"].append({"sample": "nosuch"}))
        self.assertIn("channels[sr].processes[4].sample: unknown sample 'nosuch'", p)
        p = self.problems(lambda c: c["uncertainties"]["lnN"][0].update(processes=["ghost"]))
        self.assertIn("uncertainties.lnN[0].processes: process 'ghost' matches nothing", p)
        p = self.problems(lambda c: c["rate_params"][0].update(channels=["nosuch"]))
        self.assertIn("rate_params[0].channels: channel 'nosuch' matches nothing", p)
        p = self.problems(lambda c: c["samples"].append(copy.deepcopy(c["samples"][0])))
        self.assertIn("duplicate sample name", p)
        p = self.problems(lambda c: c["samples"].append(dict(c["samples"][0], name="unused")))
        self.assertIn("samples[unused]: enabled but used by no channel", p)

    def test_observable_name_clash(self):
        p = self.problems(lambda c: c["channels"][1]["observable"].update(name="p_sr"))
        self.assertIn("channels[cr].observable.name: observable 'p_sr' is already used", p)

    def test_variation_forms(self):
        v = lambda c: c["channels"][0]["processes"][0]["variations"].__setitem__(0, {"name": "x"})  # noqa: E731
        self.assertIn("give either systematic+set", self.problems(v))
        v = lambda c: c["channels"][0]["processes"][0]["variations"][0].pop("down")  # noqa: E731
        self.assertIn("give both up and down", self.problems(v))

    def test_unknown_overrides(self):
        cfg = example()
        for key, msg in (("scale.nosuch", "unknown sample 'nosuch'"), ("lnN.nosuch", "unknown lnN uncertainty"),
                         ("exposure.dio", "normalized by 'ngen'"), ("npot.cosmics", "normalized by 'livetime'"),
                         ("window_lo.nosuch", "unknown channel"), ("frobnicate", "unknown override"),
                         ("enable.nosuch", "unknown sample"), ("scale.signal", "expected a number")):
            with self.assertRaisesRegex(cb.ConfigError, msg):
                cb.parse_overrides(cfg, {key: "abc" if key == "scale.signal" else "1"})
        with self.assertRaisesRegex(cb.ConfigError, "expected 0/1"):
            cb.parse_overrides(cfg, {"enable.rpc": "maybe"})

    def test_validate_cli(self):
        cmd = [sys.executable, "-m", "mu2estat.config_builder", "--validate", EXAMPLE]
        ok = subprocess.run(cmd + ["scale.cosmics=1.2"], capture_output=True, text=True, cwd=ROOT_DIR)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("OK: example_search: 2 channels", ok.stdout)
        bad = subprocess.run(cmd + ["scale.nosuch=1"], capture_output=True, text=True, cwd=ROOT_DIR)
        self.assertEqual(bad.returncode, 1)
        self.assertIn("unknown sample 'nosuch'", bad.stderr)

    def test_missing_config(self):
        with self.assertRaisesRegex(cb.ConfigError, "no config given"):
            cb.load_config("")
        with self.assertRaisesRegex(cb.ConfigError, "does not exist"):
            cb.load_config("/nonexistent/cfg.json")


@needs_root
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="config_builder_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def yields(self, cfg=None, **ov):
        model, info = cb.make_model(cfg or EXAMPLE, hist_dir=self.dir, **ov)
        return {ch: v["yields"] for ch, v in info["channels"].items()}, model, info

    def test_weights_from_norm_trees(self):
        y, _, _ = self.yields()
        npot_rate = {"signal": 1e18 * 1e-14, "dio": 1e18 * 3e-3}
        for name, total in npot_rate.items():
            self.assertAlmostEqual(y["sr"][name] / (total / NGEN * integral(SHAPES[name], 100., 106.)), 1., places=9)
        self.assertAlmostEqual(y["sr"]["cosmics"] / (1e6 / LIVETIME * integral(SHAPES["cosmics"], 100., 106.)), 1.,
                               places=9)
        self.assertAlmostEqual(y["cr"]["dio"] / (1e18 * 3e-3 / NGEN * integral(SHAPES["dio"], 80., 95., 3.)), 1.,
                               places=9)
        self.assertNotIn("rpc", y["sr"])                           # disabled in the config

    def test_scale_cosmics_touches_only_cosmics(self):
        base, _, _ = self.yields()
        up, _, _ = self.yields(**{"scale.cosmics": "1.2"})
        for ch in base:
            for proc in base[ch]:
                want = 1.2 if proc == "cosmics" else 1.
                self.assertAlmostEqual(up[ch][proc] / base[ch][proc], want, places=12, msg=f"{ch}/{proc}")

    def test_livetime_scale_and_exposure(self):
        base, _, _ = self.yields()
        y, _, _ = self.yields(livetime_scale="2")
        for ch in base:
            for proc in base[ch]:
                self.assertAlmostEqual(y[ch][proc] / base[ch][proc], 2. if proc == "cosmics" else 1., places=12)
        y, _, _ = self.yields(**{"exposure.cosmics": "3e6"})
        self.assertAlmostEqual(y["sr"]["cosmics"] / base["sr"]["cosmics"], 3., places=12)
        self.assertAlmostEqual(y["sr"]["dio"] / base["sr"]["dio"], 1., places=12)

    def test_signal_ngen_overrides(self):
        base, _, _ = self.yields()
        y, _, _ = self.yields(signal_scale="5", **{"npot.dio": "2e18", "rate.dio": "2.25e-3"})
        self.assertAlmostEqual(y["sr"]["signal"] / base["sr"]["signal"], 5., places=12)
        self.assertAlmostEqual(y["cr"]["dio"] / base["cr"]["dio"], 1.5, places=12)
        self.assertAlmostEqual(y["sr"]["cosmics"] / base["sr"]["cosmics"], 1., places=12)

    def test_window_overrides(self):
        _, _, info = self.yields(**{"window_lo": "101", "bin_width.cr": "0.5"})   # window_lo skips the fixed-window CR
        self.assertEqual(info["channels"]["sr"]["window"], [101., 106.])
        self.assertEqual(info["channels"]["cr"]["window"], [80., 95.])
        self.assertEqual(info["channels"]["cr"]["bin_width"], 0.5)
        y, _, _ = self.yields(**{"window_lo.sr": "104", "window_hi.sr": "106"})
        want = 1e18 * 1e-14 / NGEN * integral(SHAPES["signal"], 104., 106.)
        self.assertAlmostEqual(y["sr"]["signal"] / want, 1., places=9)

    def test_enable_new_background(self):
        base, _, _ = self.yields()
        y, model, _ = self.yields(**{"enable.rpc": "1"})
        self.assertEqual(set(y["sr"]) - set(base["sr"]), {"rpc"})
        self.assertAlmostEqual(y["sr"]["rpc"] / (1e18 * 1e-5 / NGEN * integral(SHAPES["rpc"], 100., 106.)), 1.,
                               places=9)
        self.assertEqual(y["cr"].keys(), base["cr"].keys())
        # and a sample enabled in the config can be switched off: its uncertainties go with it
        y, model, _ = self.yields(**{"enable.cosmics": "0"})
        self.assertNotIn("cosmics", y["sr"])
        self.assertNotIn("cosmics_norm", [n.name for n in model.nuisances])

    def test_config_can_enable_a_sample(self):
        cfg = example()
        cfg["samples"][3]["enabled"] = True
        y, _, _ = self.yields(cfg)
        self.assertIn("rpc", y["sr"])
        y, _, _ = self.yields(cfg, **{"enable.rpc": "0"})
        self.assertNotIn("rpc", y["sr"])

    def test_missing_norm_info_fails_loudly(self):
        with tempfile.TemporaryDirectory(dir=self.tmp) as d:
            write_all(d, dio={"ngen_ok": 0}, cosmics={"live_ok": 0})
            with self.assertRaisesRegex(cb.ConfigError, r"sample 'dio' \(ngen normalization\).*N\(generated\) is not "
                                                        r"available.*Nothing is estimated"):
                cb.make_model(EXAMPLE, hist_dir=d)
        with tempfile.TemporaryDirectory(dir=self.tmp) as d:   # a new directory: ROOT files stay open by path
            write_all(d, cosmics={"live_ok": 0})
            with self.assertRaisesRegex(cb.ConfigError, r"sample 'cosmics' \(livetime normalization\).*livetime is not "
                                                        r"available"):
                cb.make_model(EXAMPLE, hist_dir=d)
            cb.make_model(EXAMPLE, hist_dir=d, **{"enable.cosmics": "0"})   # a sample that is switched off is not needed
        with self.assertRaisesRegex(cb.ConfigError, "not found"):
            cb.make_model(EXAMPLE, hist_dir=os.path.join(self.tmp, "nowhere"))

    def test_expected_method_and_parts(self):
        cfg = example()
        cfg["samples"][1]["normalization"] = {"method": "expected", "events": 1000.}
        y, _, _ = self.yields(cfg)
        # 'expected' scales the raw histogram by expected / events seen (Norm nseen = 100)
        self.assertAlmostEqual(y["sr"]["dio"] / (1000. / 100 * integral(SHAPES["dio"], 100., 106.)), 1., places=9)
        y, _, _ = self.yields(cfg, **{"expected.dio": "500"})
        self.assertAlmostEqual(y["sr"]["dio"] / (500. / 100 * integral(SHAPES["dio"], 100., 106.)), 1., places=9)
        # split cosmics: each part is normalized to the exposure on its own livetime
        cfg = example()
        shutil.copy(os.path.join(self.dir, "ConvAna.cnv_ana.cosmics.root"), os.path.join(self.dir, "cosmics2.root"))
        cfg["samples"][2]["files"].append("cosmics2.root")
        y, _, _ = self.yields(cfg)
        self.assertAlmostEqual(y["sr"]["cosmics"] / (2 * 1e6 / LIVETIME * integral(SHAPES["cosmics"], 100., 106.)), 1.,
                               places=9)

    def test_multi_channel_rate_param_and_uncertainties(self):
        _, model, _ = self.yields()
        self.assertEqual(sorted(model.channels), ["cr", "sr"])
        self.assertEqual([r[0] for r in model.rate_params], ["dio_norm", "yieldScale"])
        out = os.path.join(self.tmp, "card")
        cb.build(out, config=EXAMPLE, hist_dir=self.dir, **{"lnN.cosmics_norm": "1.5"})
        card = open(os.path.join(out, "combined.txt")).read()
        self.assertRegex(card, r"dio_norm\s+rateParam\s+\S*\s+dio")
        self.assertRegex(card, r"cosmics_norm\s+lnN[^\n]*1\.5")
        self.assertIn("momentum_scale", card)
        self.assertIn("signal_scale_syst", card)
        self.assertTrue(os.path.isfile(os.path.join(out, "config_builder.json")))

    @needs_combine
    def test_end_to_end_limits(self):
        out = os.path.join(self.tmp, "e2e")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        r = subprocess.run([sys.executable, "-m", "mu2estat", "run", "limits", "--builder", "mu2estat.config_builder",
                            "--out", out, "--json", os.path.join(self.tmp, "e2e.json"),
                            "--build-param", f"config={EXAMPLE}", "--build-param", f"hist_dir={self.dir}",
                            "--build-param", "scale.cosmics=1.2", "--build-param", "enable.rpc=1"],
                           capture_output=True, text=True, cwd=ROOT_DIR, env=env, timeout=600)
        with open(os.path.join(self.tmp, "e2e.json")) as f:
            res = json.load(f)
        self.assertEqual(res["status"], "success", (res.get("message"), r.stderr[-500:]))
        self.assertGreater(res["metadata"]["limit_exp"] if "limit_exp" in res["metadata"] else 1., 0.)
        with open(os.path.join(out, "model", "config_builder.json")) as f:
            self.assertEqual(json.load(f)["overrides"]["scale.cosmics"], 1.2)


if __name__ == "__main__":
    unittest.main()
