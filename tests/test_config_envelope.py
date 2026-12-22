"""config_builder /2: channel `envelope` (discrete profiling) and `data` blocks, the samples flagged `data`, and the
overrides envelope[.<ch>], data[.<ch>] and data_model.

Run: python -m unittest tests.test_config_envelope   (in the Combine environment; see AGENTS.md)."""

import copy
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mu2estat import config_builder as cb  # noqa: E402
from test_config_builder import EXAMPLE, NORM, needs_root, write_all, write_file  # noqa: E402

ENV = {"families": {"exponential": [1, 1], "chebychev": [1, 2]}, "absorbs": "*", "chisq_p_min": 0.001,
       "ftest_p_max": 0.2}


def example(envelope=True, data=None):
    with open(EXAMPLE) as f:
        cfg = json.load(f)
    cfg["schema"] = cb.SCHEMA
    cfg["workspace"] = True
    sr = cfg["channels"][0]
    sr["blind"] = [102., 104.]
    if envelope:
        sr["envelope"] = copy.deepcopy(ENV)
    if data is not None:
        sr["data"] = data
    for smp in cfg["samples"]:
        if smp["name"] in ("dio", "rpc"):
            smp["scale"] = 1e-9 if smp["name"] == "dio" else 1e-7                         # a few hundred events per channel: fits that converge
    cfg["samples"].append({"name": "data", "files": ["ConvAna.cnv_ana.data.root"], "data": True,
                           "normalization": {"method": "weight", "weight": 1.}})
    return cfg


def problems(cfg):
    return "\n".join(cb.validate_config(cfg))


class ExampleTests(unittest.TestCase):
    def test_exported_envelope_config(self):
        with open(os.path.join(ROOT_DIR, "examples", "run1a", "mumep_40_env.json")) as f:
            cfg = json.load(f)
        self.assertEqual(cb.validate_config(cfg), [])
        sr = cfg["channels"][0]
        self.assertEqual((sr["blind"], sr["data"], sr["envelope"]["absorbs"]), ([90., 93.], {"source": "asimov"}, "*"))
        self.assertEqual(sorted(s["name"] for s in cfg["samples"] if s.get("data")), ["data_mds3c", "data_mds3d"])
        lumi = next(x for x in cfg["uncertainties"]["lnN"] if x["name"] == "lumi")
        self.assertIn("!env", lumi["processes"])
        keys = {k["key"] for k in cb.describe_config(cfg)["knobs"]}
        self.assertTrue({"envelope.set_40", "data.set_40", "data_model", "data"} <= keys)
        self.assertTrue(cb.validate_report(cfg, {"data": "sample:data_mds3c", "envelope": "0"})["ok"])


class SchemaTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(cb.validate_config(example()), [])
        for d in ({"source": "asimov"}, {"source": "toy", "seed": 7}, {"source": "sample", "sample": "data"},
                  {"source": "sample", "sample": "data", "hist": "trk_50/obs"}, {"source": "file", "file": "x.root", "hist": "h"},
                  {"source": "model", "model": "/some/model"}):
            self.assertEqual(cb.validate_config(example(data=d)), [], d)

    def test_envelope_keys(self):
        for key in ENV:
            cfg = example()
            del cfg["channels"][0]["envelope"][key]
            self.assertIn(key, problems(cfg), key)
        cfg = example()
        cfg["channels"][0]["envelope"]["families"] = {"nonsense": [1, 2]}
        self.assertIn("unknown family", problems(cfg))
        cfg["channels"][0]["envelope"]["families"] = {"chebychev": [3, 1]}
        self.assertIn("min_order", problems(cfg))
        cfg = example()
        cfg["channels"][0]["envelope"]["ftest_p_max"] = 2.
        self.assertIn("p-value", problems(cfg))
        cfg = example()
        cfg["channels"][0]["envelope"]["extra"] = 1
        self.assertIn("unknown key", problems(cfg))
        cfg = example()
        cfg["channels"][0]["envelope"]["name"] = "dio"
        self.assertIn("also a process", problems(cfg))

    def test_envelope_optionals_validated(self):
        cfg = example()
        cfg["channels"][0]["envelope"].update(enforce_ftest=True, keep_all=False, penalty=0.5, starts=4, title="x",
                                              force_orders={"chebychev": 2})
        self.assertEqual(cb.validate_config(cfg), [])
        cfg["channels"][0]["envelope"]["starts"] = 1.5
        self.assertIn("integer", problems(cfg))

    def test_data_keys(self):
        for d, word in (({"source": "magic"}, "unknown data source"), ({"source": "toy"}, "seed"),
                        ({"source": "toy", "seed": 1.5}, "integer"), ({"source": "sample"}, "sample"),
                        ({"source": "sample", "sample": "nobody"}, "unknown sample"), ({"source": "file"}, "file"),
                        ({"source": "model"}, "model"), ({"source": "asimov", "seed": 1}, "not used")):
            self.assertIn(word, problems(example(data=d)), d)

    def test_v1_rejects_the_new_keys(self):
        for edit in (lambda c: c["channels"][0].update(data={"source": "asimov"}),
                     lambda c: c["samples"][-1].update(data=True)):
            cfg = example()
            edit(cfg)
            cfg["schema"] = cb.SCHEMA_V1
            self.assertIn("requires schema", problems(cfg))
        cfg = example()
        cfg["schema"] = cb.SCHEMA_V1
        self.assertIn("envelope", problems(cfg))

    def test_data_sample_may_feed_no_channel(self):
        cfg = example()
        self.assertEqual(cb.validate_config(cfg), [])
        cfg["samples"][-1]["data"] = False
        self.assertIn("used by no channel", problems(cfg))

    def test_selections_may_name_the_envelope(self):
        cfg = example()
        cfg["uncertainties"]["lnN"].append({"name": "lumi", "kappa": 1.1, "processes": ["!env", "!cosmics"]})
        self.assertEqual(cb.validate_config(cfg), [])
        cfg = example(envelope=False)
        cfg["uncertainties"]["lnN"].append({"name": "lumi", "kappa": 1.1, "processes": ["!env"]})
        self.assertIn("matches nothing", problems(cfg))

    def test_overrides(self):
        cfg = example()
        ov = cb.parse_overrides(cfg, {"envelope.sr": "0", "data.sr": "toy:5", "data_model": "/m"})
        self.assertEqual((ov["envelope"], ov["data"], ov["data_model"]), ({"sr": False}, {"sr": {"source": "toy", "seed": 5}}, "/m"))
        self.assertEqual(cb.parse_overrides(cfg, {"envelope": "1"})["envelope"], {None: True})
        for text, want in (("asimov", {"source": "asimov"}), ("toy", {"source": "toy", "seed": cb.DEFAULT_TOY_SEED}),
                           ("sample:data", {"source": "sample", "sample": "data"}),
                           ("sample:data:trk_50/obs", {"source": "sample", "sample": "data", "hist": "trk_50/obs"}),
                           ("file:/a/b.root:h/x", {"source": "file", "file": "/a/b.root", "hist": "h/x"}),
                           ("file:/a/b.root", {"source": "file", "file": "/a/b.root"})):
            self.assertEqual(cb.parse_overrides(cfg, {"data": text})["data"][None], want, text)
        for bad in ({"envelope.cr": "1"}, {"envelope.nowhere": "0"}, {"envelope": "maybe"}, {"data": "toy:x"}, {"data": "toy:-1"},
                    {"data": "sample:nobody"}, {"data": "dream"}, {"data.nowhere": "asimov"}, {"data_model.sr": "/m"}):
            with self.assertRaises(cb.ConfigError, msg=bad):
                cb.parse_overrides(cfg, bad)
        with self.assertRaises(cb.ConfigError):               # envelope=1 where no channel has a block
            cb.parse_overrides(example(envelope=False), {"envelope": "1"})
        v1 = example(envelope=False)
        v1["schema"] = cb.SCHEMA_V1
        v1["channels"][0].pop("blind")
        v1["samples"].pop()
        for key in ("envelope.sr", "data", "data_model"):
            with self.assertRaises(cb.ConfigError, msg=key):
                cb.parse_overrides(v1, {key: "0"})

    def test_describe(self):
        d = cb.describe_config(example())
        keys = {k["key"]: k for k in d["knobs"]}
        for key in ("envelope.sr", "envelope", "data.sr", "data.cr", "data", "data_model"):
            self.assertIn(key, keys)
        self.assertNotIn("envelope.cr", keys)
        self.assertEqual(keys["data.sr"]["value"], "asimov")
        sr = next(c for c in d["channels"] if c["name"] == "sr")
        self.assertEqual(sr["envelope"]["absorbs"], "*")
        self.assertEqual(sr["data"], {"source": "asimov"})
        keys = {k["key"] for k in cb.describe_config(example(envelope=False))["knobs"]}
        self.assertNotIn("envelope", keys)

    def test_family_list_matches_mu2ecombine(self):
        try:
            import mu2ecombine
        except ImportError:
            self.skipTest("needs ROOT")
        self.assertEqual(tuple(cb.ENVELOPE_FAMILIES), tuple(mu2ecombine.ALL_FAMILIES))
        with open(os.path.join(ROOT_DIR, "examples", "run1a", "mumep_40_env.json")) as f:
            exported = json.load(f)["channels"][0]["envelope"]["families"]
        self.assertEqual({f: list(o) for f, o in mu2ecombine.DEFAULT_FAMILIES.items()}, exported)


@needs_root
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="config_envelope_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)
        norm = dict(NORM, ngen=0, ngen_ok=0, live_ok=0)
        write_file(os.path.join(cls.dir, "ConvAna.cnv_ana.data.root"), lambda x: 4. + 0.05 * (x - 70.), norm)
        import ROOT
        f = ROOT.TFile(os.path.join(cls.tmp, "plain.root"), "RECREATE")      # a plain ROOT file with histogram 'dir/h'
        f.mkdir("dir").cd()
        h = ROOT.TH1D("h", "", 100, 70., 120.)
        for i in range(1, 101):
            h.SetBinContent(i, 7.)
        h.Write()
        f.Close()
        cls.out = {}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def make(self, cfg=None, **ov):
        return cb.make_model(cfg or example(), hist_dir=self.dir, **ov)

    def results(self, cfg=None, **ov):
        model, info = self.make(cfg, **ov)
        return model.build(), info

    def test_envelope_process_and_absorbed(self):
        model, info = self.make()
        sr = model.channels["sr"]
        self.assertEqual(list(sr.processes)[-1], "env")
        self.assertEqual(sr.processes["env"].title, "Background envelope")
        self.assertEqual(sr.processes["env"].shape.absorbs, ["*"])
        self.assertEqual(sr.processes["env"].shape.families, {"exponential": (1, 1), "chebychev": (1, 2)})
        self.assertEqual((sr.processes["env"].shape.chisq_p_min, sr.processes["env"].shape.ftest_p_max), (0.001, 0.2))
        self.assertEqual(sr.blind, (102., 104.))
        self.assertNotIn("env", model.channels["cr"].processes)
        self.assertEqual(info["channels"]["sr"]["envelope"]["name"], "env")
        self.assertNotIn("env", info["channels"]["sr"]["yields"])

    def test_envelope_settings_reach_mu2ecombine(self):
        cfg = example()
        cfg["channels"][0]["envelope"].update(name="bkg", title="Data driven", enforce_ftest=False, keep_all=True, penalty=0.7,
                                              starts=2, absorbs=["cosmics", "rpc"], force_orders={"chebychev": 2})
        model, _ = self.make(cfg)
        p = model.channels["sr"].processes["bkg"]
        e = p.shape
        self.assertEqual((p.title, e.enforce_ftest, e.keep_all, e.penalty, e.starts, e.absorbs, e.force_orders),
                         ("Data driven", False, True, 0.7, 2, ["cosmics", "rpc"], {"chebychev": 2}))

    def test_build_absorbs_backgrounds(self):
        results, info = self.results()
        r = results["sr"]
        self.assertEqual(r.absorbed, ["cosmics", "dio"])
        self.assertIn("env", r.processes)
        self.assertEqual(r.data_source, "asimov")

    def test_override_switches_the_envelope_off(self):
        for key in ("envelope.sr", "envelope"):
            model, info = self.make(**{key: "0"})
            self.assertNotIn("env", model.channels["sr"].processes, key)
            self.assertNotIn("envelope", info["channels"]["sr"])
        model, _ = self.make(example(), **{"envelope.sr": "1"})
        self.assertIn("env", model.channels["sr"].processes)
        a, _ = self.make(example(envelope=False))
        b, _ = self.make(**{"envelope": "0"})
        self.assertEqual(list(a.channels["sr"].processes), list(b.channels["sr"].processes))

    def test_envelope_is_a_process_for_rate_params_and_scale(self):
        cfg = example()
        cfg["scale_params"] = {"processes": "*", "range": [0., 100.], "frozen": True}
        cfg["uncertainties"]["lnN"].append({"name": "lumi", "kappa": 1.1, "processes": ["signal", "env"]})
        model, _ = self.make(cfg)
        names = {r[0]: r[1] for r in model.rate_params}
        self.assertEqual(names["scale_env"], "env")
        self.assertIn("scale_dio", names)

    def test_data_asimov_by_default_and_toy(self):
        results, _ = self.results()
        asimov = results["sr"].data
        self.assertEqual(results["sr"].data_source, "asimov")
        toy1, info = self.results(data="toy:11")
        toy1b, _ = self.results(data="toy:11")
        toy2, _ = self.results(data="toy:12")
        h = lambda r: [r["sr"].data.GetBinContent(i) for i in range(1, r["sr"].data.GetNbinsX() + 1)]
        self.assertEqual(h(toy1), h(toy1b))
        self.assertNotEqual(h(toy1), h(toy2))
        self.assertTrue(all(float(v).is_integer() for v in h(toy1)))
        self.assertEqual(toy1["sr"].data_source, "data")
        self.assertEqual(info["channels"]["sr"]["data"]["source"], "toy")
        # a Poisson draw of the expected backgrounds (the envelope is not in the draw): equals numpy's directly
        import numpy as np
        results0, _ = self.results(**{"envelope": "0"})
        bkg = sum(results0["sr"].expected[p] for p in results0["sr"].expected if p != "signal")
        want = np.random.default_rng(11)
        want_sr = want.poisson(bkg)
        self.assertEqual(h(toy1), [float(x) for x in want_sr])
        self.assertAlmostEqual(sum(h(results)), float(bkg.sum()), places=9)

    def test_toy_channels_share_one_generator_in_channel_order(self):
        import numpy as np
        cfg = example(envelope=False, data={"source": "toy", "seed": 3})
        cfg["channels"][1]["data"] = {"source": "toy", "seed": 3}
        results, _ = self.results(cfg)
        exp = self.results(example(envelope=False))[0]
        rng = np.random.default_rng(3)
        for ch in ("sr", "cr"):
            bkg = sum(exp[ch].expected[p] for p in exp[ch].expected if not exp[ch].channel.processes[p].signal)
            got = [results[ch].data.GetBinContent(i) for i in range(1, results[ch].data.GetNbinsX() + 1)]
            self.assertEqual(got, [float(x) for x in rng.poisson(bkg)], ch)

    def test_data_sample(self):
        r, info = self.results(example(envelope=False), data="sample:data")
        d = r["sr"].data
        # the data file's trk_40/obs rebinned to the window (4 + 0.05 (x - 70)) x weight 1
        self.assertGreater(d.Integral(), 0.)
        self.assertEqual(r["sr"].data_source, "data")
        self.assertAlmostEqual(info["channels"]["sr"]["data"]["integral"], d.Integral(), places=9)
        self.assertAlmostEqual(d.GetBinContent(1), 4. + 0.05 * (100.25 - 70.), places=9)
        # the same through the config block and with another histogram
        cfg = example(envelope=False, data={"source": "sample", "sample": "data", "hist": "trk_50/obs"})
        r2, _ = self.results(cfg)
        self.assertGreater(r2["sr"].data.Integral(), r["sr"].data.Integral() * 2.5)       # the CR histogram is 3x
        # scale.<sample> acts on the data too
        r3, _ = self.results(example(envelope=False), data="sample:data", **{"scale.data": "2"})
        self.assertAlmostEqual(r3["sr"].data.Integral(), 2. * d.Integral(), places=9)

    def test_data_file_plain_and_ntuple(self):
        path = os.path.join(self.tmp, "plain.root")
        r, _ = self.results(example(envelope=False), data=f"file:{path}:dir/h")
        self.assertEqual(r["sr"].data.GetBinContent(1), 7.)                      # the plain file's bins are 0.5 wide
        r2, _ = self.results(example(envelope=False), data=f"file:{os.path.join(self.dir, 'ConvAna.cnv_ana.data.root')}:trk_40/obs")
        r3, _ = self.results(example(envelope=False), data="sample:data")
        self.assertAlmostEqual(r2["sr"].data.Integral(), r3["sr"].data.Integral(), places=9)
        with self.assertRaises(cb.ConfigError):
            self.make(example(envelope=False), data=f"file:{path}:dir/missing")

    def test_data_model(self):
        out = os.path.join(self.tmp, "template_model")
        cb.build(out, config=example(envelope=False), hist_dir=self.dir, plots="0", data="toy:5")
        r, _ = self.results(**{"data_model": out})
        toy, _ = self.results(example(envelope=False), data="toy:5")
        for ch in ("sr", "cr"):
            a = [r[ch].data.GetBinContent(i) for i in range(1, r[ch].data.GetNbinsX() + 1)]
            b = [toy[ch].data.GetBinContent(i) for i in range(1, toy[ch].data.GetNbinsX() + 1)]
            self.assertEqual(a, b, ch)
        # a workspace channel: the data set of the model
        wm = os.path.join(self.tmp, "ws_model")
        cb.build(wm, config=example(envelope=False), hist_dir=self.dir, plots="0", data="toy:5", workspace="1")
        r2, _ = self.results(**{"data_model": wm})
        self.assertEqual(r2["sr"].data.Integral(), toy["sr"].data.Integral())
        with self.assertRaises(cb.ConfigError):
            self.make(**{"data_model": os.path.join(self.tmp, "nowhere")})

    def test_data_model_wins_over_data(self):
        out = os.path.join(self.tmp, "template_model2")
        cb.build(out, config=example(envelope=False), hist_dir=self.dir, plots="0", data="toy:5")
        r, _ = self.results(**{"data_model": out, "data": "toy:6"})
        toy, _ = self.results(example(envelope=False), data="toy:5")
        self.assertEqual(r["sr"].data.Integral(), toy["sr"].data.Integral())

    def test_disabled_data_sample_is_an_error(self):
        with self.assertRaises(cb.ConfigError):
            self.make(example(envelope=False), data="sample:data", **{"enable.data": "0"})

    def test_build_records_the_envelope(self):
        out = os.path.join(self.tmp, "env_model")
        cb.build(out, config=example(), hist_dir=self.dir, plots="0")
        with open(os.path.join(out, "config_builder.json")) as f:
            info = json.load(f)
        e = info["channels"]["sr"]["envelope"]
        self.assertEqual(e["absorbs"], "*")
        self.assertEqual(e["written"]["absorbed"], ["cosmics", "dio"])
        self.assertTrue(e["written"]["accepted"])
        self.assertEqual(info["channels"]["sr"]["data"]["source"], "asimov")


if __name__ == "__main__":
    unittest.main()
