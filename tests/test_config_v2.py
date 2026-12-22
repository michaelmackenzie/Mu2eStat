"""mu2estat.config_builder schema /2: explicit-number normalization, blind windows, workspaces, groups, frozen rate
parameters, scale parameters, header lines. The schema checks need no ROOT; the build tests use the synthetic Mu2eEvtAna
files of test_config_builder.

Run: python -m unittest tests.test_config_v2   (in the Combine environment; see AGENTS.md)."""

import copy
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

ROOT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mu2estat import config_builder as cb  # noqa: E402
from test_config_builder import (EXAMPLE, LIVETIME, NGEN, SHAPES, integral, needs_root, write_all)  # noqa: E402

V1 = "mu2estat.config_builder/1"


def example(**top):
    with open(EXAMPLE) as f:
        cfg = json.load(f)
    cfg["schema"] = cb.SCHEMA
    cfg.update(top)
    return cfg


def sample(cfg, name):
    return next(s for s in cfg["samples"] if s["name"] == name)


class SchemaTests(unittest.TestCase):
    def problems(self, mutate, schema=None):
        cfg = example()
        mutate(cfg)
        if schema:
            cfg["schema"] = schema
        return "\n".join(cb.validate_config(cfg))

    def test_v1_config_still_valid_and_v2_keys_need_v2(self):
        with open(EXAMPLE) as f:
            self.assertEqual(cb.validate_config(json.load(f)), [])
        self.assertEqual(cb.validate_config(example()), [])
        p = self.problems(lambda c: c.update(workspace=True), schema=V1)
        self.assertIn(f"workspace: requires schema {cb.SCHEMA!r}", p)
        p = self.problems(lambda c: c["channels"][0].update(blind=[100, 101]), schema=V1)
        self.assertIn("channels[sr].blind: requires schema", p)
        p = self.problems(lambda c: sample(c, "dio")["normalization"].update(ngen=1e6), schema=V1)
        self.assertIn("samples[dio].normalization.ngen: requires schema", p)
        p = self.problems(lambda c: sample(c, "dio").update(normalization={"method": "weight", "weight": 1.}), schema=V1)
        self.assertIn("samples[dio].normalization.method: 'weight' requires schema", p)
        p = self.problems(lambda c: c["uncertainties"]["lnN"][0].update(group="rate"), schema=V1)
        self.assertIn("uncertainties.lnN[0].group: requires schema", p)
        p = self.problems(lambda c: c["rate_params"][0].update(frozen=True), schema=V1)
        self.assertIn("rate_params[0].frozen: requires schema", p)

    def test_explicit_normalization(self):
        n = lambda c: sample(c, "dio")["normalization"]                                     # noqa: E731
        self.assertEqual(self.problems(lambda c: n(c).update(ngen=1e7, events=9000000, spectrum_width=32.)), "")
        p = self.problems(lambda c: n(c).update(events=1000))
        self.assertIn("samples[dio].normalization.events: the completeness 'events' needs the explicit 'ngen'", p)
        p = self.problems(lambda c: sample(c, "cosmics")["normalization"].update(events=1000))
        self.assertIn("normalization.events: the completeness 'events' needs the explicit 'generated_livetime'", p)
        p = self.problems(lambda c: n(c).update(ngen=-1))
        self.assertIn("samples[dio].normalization.ngen: must be positive", p)
        p = self.problems(lambda c: n(c).update(generated_livetime=1e5))
        self.assertIn("samples[dio].normalization.generated_livetime: not used by method 'ngen'", p)
        p = self.problems(lambda c: sample(c, "cosmics")["normalization"].update(spectrum_width=2.))
        self.assertIn("samples[cosmics].normalization.spectrum_width: not used by method 'livetime'", p)

        def weight(c):
            sample(c, "dio")["normalization"] = {"method": "weight", "weight": 2.5e-3, "events": 100}
        self.assertEqual(self.problems(weight), "")

        def weight_missing(c):
            sample(c, "dio")["normalization"] = {"method": "weight"}
        self.assertIn("samples[dio].normalization.weight: required by method 'weight'", self.problems(weight_missing))

        def parts(c):
            s = sample(c, "cosmics")
            s["files"] = ["a.root", "b.root"]
            s["files_mode"] = "parts"
            s["normalization"].update(generated_livetime=1e5)
        self.assertIn("samples[cosmics].files_mode: an explicit 'generated_livetime' is the total of all the files",
                      self.problems(parts))

    def test_card_and_model_keys(self):
        def good(c):
            c["workspace"] = True
            c["channels"][0]["blind"] = [101.0, 103.5]
            c["card_comments"] = ["N(POT): 1e18"]
            c["figure_label"] = ["#bf{Mu2e}", None]
            c["groups"] = {"rate": ["cosmics_*", "rpc_norm"], "stat": "mcstat_*"}
            c["uncertainties"]["lnN"][0]["group"] = "rate"
            c["rate_params"][0]["frozen"] = True
            c["scale_params"] = {"processes": ["dio", "cosmics"], "range": [0, 50], "frozen": False}
            c["uncertainties"]["params"] = [{"name": "prior", "mean": 0.1, "sigma": 0.5}]
            sample(c, "dio")["color"] = "#ff8800"
            sample(c, "signal")["color"] = 600
        self.assertEqual(self.problems(good), "")
        self.assertIn("channels[sr].blind: expected [lo, hi] with lo < hi", self.problems(lambda c: c["channels"][0].update(blind=[3, 1])))
        self.assertIn("figure_label: expected [left, right]", self.problems(lambda c: c.update(figure_label=[1])))
        self.assertIn("card_comments: expected a list of one-line strings", self.problems(lambda c: c.update(card_comments=["a\nb"])))
        self.assertIn("groups.rate: pattern 'nothing*' matches no nuisance", self.problems(lambda c: c.update(groups={"rate": "nothing*"})))
        self.assertIn("samples[dio].color: expected a ROOT color index or a string '#rrggbb'",
                      self.problems(lambda c: sample(c, "dio").update(color="red")))
        self.assertIn("scale_params.processes: process 'nope' matches nothing",
                      self.problems(lambda c: c.update(scale_params={"processes": ["nope"]})))
        self.assertIn("scale_params: the rate parameter 'scale_dio' is also declared in rate_params",
                      self.problems(lambda c: (c["rate_params"].append({"name": "scale_dio", "processes": ["dio"]}),
                                               c.update(scale_params={}))))
        self.assertIn("uncertainties.params[0].sigma: must be positive",
                      self.problems(lambda c: c["uncertainties"].update(params=[{"name": "p", "sigma": 0}])))

    def test_variation_mode_validated(self):
        def mode(m):
            def f(c):
                c["channels"][0]["processes"][0]["variations"][0]["mode"] = m
            return f
        self.assertEqual(self.problems(mode("shape_only")), "")
        self.assertIn("variations[0].mode: unknown mode 'normalized', use one of shape, shape_only, rate",
                      self.problems(mode("normalized")))
        self.assertIn("variations[0].mode: unknown mode 'bogus'", self.problems(mode("bogus"), schema=V1))

    def test_overrides_and_knobs(self):
        cfg = example()
        sample(cfg, "dio")["normalization"].update(ngen=1e7)
        sample(cfg, "cosmics")["normalization"].update(generated_livetime=2e5)
        d = cb.describe_config(cfg)
        self.assertEqual(d["schema"], cb.SCHEMA)
        self.assertEqual(d["problems"], [])
        knobs = {k["key"]: k for k in d["knobs"]}
        self.assertEqual(knobs["ngen.dio"]["value"], 1e7)
        self.assertIsNone(knobs["ngen.signal"]["value"])
        self.assertEqual(knobs["generated_livetime.cosmics"]["value"], 2e5)
        self.assertNotIn("ngen.cosmics", knobs)
        self.assertNotIn("generated_livetime.dio", knobs)
        for key in ("npot_scale", "poi_lo", "poi_hi", "workspace", "spectrum_width.dio", "events.dio", "events.cosmics"):
            self.assertIn(key, knobs)
        self.assertEqual(knobs["poi_hi"]["value"], 1000)
        self.assertEqual(d["channels"][0]["blind"], None)
        ov = cb.parse_overrides(cfg, {"ngen.dio": "2e7", "npot_scale": "2", "poi_lo": "-5", "poi_hi": "7", "workspace": "1",
                                      "generated_livetime.cosmics": 3e5})
        self.assertEqual((ov["ngen"], ov["npot_scale"], ov["poi_lo"], ov["poi_hi"], ov["workspace"]),
                         ({"dio": 2e7}, 2., -5., 7., True))
        for key, msg in (("ngen.cosmics", "sample 'cosmics' is normalized by 'livetime', ngen applies to 'ngen'"),
                         ("weight.dio", "weight applies to 'weight'"), ("ngen.nope", "unknown sample 'nope'"),
                         ("npot_scale", "must be positive"), ("poi_lo", "expected a number")):
            with self.assertRaisesRegex(cb.ConfigError, msg):
                cb.parse_overrides(cfg, {key: "0" if key == "npot_scale" else "x" if key == "poi_lo" else "1e5"})
        with self.assertRaisesRegex(cb.ConfigError, "the POI range .* is empty"):
            cb.parse_overrides(cfg, {"poi_lo": "5000"})
        v1 = json.load(open(EXAMPLE))
        with self.assertRaisesRegex(cb.ConfigError, "requires schema"):
            cb.parse_overrides(v1, {"ngen.dio": "1e6"})
        self.assertEqual(cb.parse_overrides(v1, {"npot_scale": "2"})["npot_scale"], 2.)


class Run1AExampleTests(unittest.TestCase):
    """The configs written by examples/run1a/export_config.py are valid, explicit and free of absolute paths."""
    DIR = os.path.join(ROOT_DIR, "examples", "run1a")

    def files(self):
        return sorted(f for f in os.listdir(self.DIR) if f.endswith(".json"))

    def test_examples_validate_and_describe(self):
        self.assertEqual(self.files(), ["mumem_75.json", "mumem_75_cr4000.json", "mumep_40.json", "mumep_40_cr4000.json",
                                       "mumep_40_env.json", "mumep_40_rmcfree.json"])
        for f in self.files():
            path = os.path.join(self.DIR, f)
            with open(path) as fh:
                cfg = json.load(fh)
            self.assertEqual(cb.validate_config(cfg), [], f)
            self.assertEqual(cfg["schema"], cb.SCHEMA)
            self.assertEqual(cfg["name"] + ".json", f)
            self.assertTrue(cfg["workspace"])
            self.assertEqual(cfg["hist_dir"], "$CONVANA_HIST_PATH")
            for s in cfg["samples"]:
                self.assertFalse(any(os.path.isabs(x) for x in s["files"]), s)
                n = s["normalization"]
                if s.get("data"):                       # a data ensemble: unweighted histograms
                    self.assertEqual(n, {"method": "weight", "weight": 1.})
                    continue
                self.assertTrue("ngen" in n or "generated_livetime" in n, s["name"])      # every count is explicit
                self.assertIn("events", n)
            d = cb.describe_config(path)
            self.assertEqual(d["problems"], [])
            keys = {k["key"] for k in d["knobs"]}
            self.assertTrue({"ngen.signal", "generated_livetime.cosmic", "npot_scale", "poi_hi"} <= keys, f)
            self.assertIsNotNone(d["channels"][0]["blind"])           # the signal region (first channel) is blinded
            self.assertTrue(cb.validate_report(path, {"npot_scale": "2", "ngen.signal": "1e7"})["ok"])

    def test_control_region_flavours(self):
        """-c 4000: signal region + charge-inverted RMC control region; the region-flag arithmetic is written out."""
        def load(name):
            with open(os.path.join(self.DIR, name)) as f:
                return json.load(f)
        for name, sel, dio_in_cr, cr_range in (("mumem_75_cr4000.json", 75, False, [94., 105.]),
                                                      ("mumep_40_cr4000.json", 40, True, [87., 97.])):
            cfg = load(name)
            sr, cr = cfg["channels"]
            self.assertEqual((sr["name"], cr["name"]), (f"set_{sel}", f"cr4000_{sel}"))
            self.assertEqual((sr["hist"], cr["hist"]), (f"trk_{sel}/obs", f"trk_{4000 + sel}/obs"))
            self.assertEqual(cr["observable"]["name"], f"obs_{4000 + sel}")
            self.assertEqual([cr["observable"]["lo"], cr["observable"]["hi"]], cr_range)
            self.assertIn("blind", sr)
            self.assertNotIn("blind", cr)                                   # no signal, no blind window
            procs = lambda ch: [p["sample"] for p in ch["processes"]]       # noqa: E731
            self.assertIn("signal", procs(sr))
            self.assertNotIn("signal", procs(cr))
            self.assertEqual("dio" in procs(cr), dio_in_cr)                 # DIO follows the track charge
            self.assertEqual("dio" in procs(sr), not dio_in_cr)
            # the RMC rate floats (rmcNorm, no rmcN, no lumi on the RMC) and the RMC spectrum power is free
            self.assertEqual([r["name"] for r in cfg["rate_params"]], ["rmcNorm"])
            self.assertNotIn("rmcN", [x["name"] for x in cfg["uncertainties"]["lnN"]])
            self.assertIn("RMCPower", cfg["uncertainties"]["unconstrained"])
            self.assertNotIn("counting", cfg)
            self.assertEqual(cb.validate_config(cfg), [])
            rmc = [p for p in cr["processes"] if p["sample"].startswith("rmc")]
            self.assertTrue(rmc and all(any(v["name"] == "RMCPower" for v in p["variations"]) for p in rmc if p["sample"].endswith("0n")
                                        or p["sample"] in ("rmc_ext", "rmc_int")))
        # the studies' other treatment of the spectrum is an override of the same file
        path = os.path.join(self.DIR, "mumem_75_cr4000.json")
        self.assertTrue(cb.validate_report(path, {"prior.RMCPower": "constrained", "prior.RMCEndpoint": "constrained"})["ok"])

    def test_rmcfree_flavour(self):
        def load(name):
            with open(os.path.join(self.DIR, name)) as f:
                return json.load(f)
        free, fixed = load("mumep_40_rmcfree.json"), load("mumep_40.json")
        self.assertEqual([r["name"] for r in free["rate_params"]], ["rmcNorm"])
        self.assertEqual(fixed["rate_params"], [])
        names = lambda c: [x["name"] for x in c["uncertainties"]["lnN"]]                  # noqa: E731
        self.assertIn("rmcN", names(fixed))
        self.assertNotIn("rmcN", names(free))
        lumi = next(x for x in free["uncertainties"]["lnN"] if x["name"] == "lumi")
        self.assertIn("!rmc*", lumi["processes"])


@needs_root
class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="config_v2_test_")
        cls.dir = os.path.join(cls.tmp, "hists")
        os.makedirs(cls.dir)
        write_all(cls.dir)
        # the same samples with no usable counts in the Norm trees (old files): the config must state them
        cls.old = os.path.join(cls.tmp, "old")
        os.makedirs(cls.old)
        write_all(cls.old, **{n: {"ngen": 0, "ngen_ok": 0, "live_ok": 0, "livetime": 0.} for n in ("signal", "dio", "cosmics", "rpc")})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def yields(self, cfg, hist_dir=None, **ov):
        model, info = cb.make_model(cfg, hist_dir=hist_dir or self.dir, **ov)
        return {ch: v["yields"] for ch, v in info["channels"].items()}, model, info

    def expect(self, name, total, count, lo=100., hi=106., k=1.):
        return total / count * integral(SHAPES[name], lo, hi, k)

    def test_explicit_numbers_replace_missing_counts(self):
        cfg = example()
        sample(cfg, "dio")["normalization"].update(ngen=2.0e6)
        sample(cfg, "cosmics")["normalization"].update(generated_livetime=4.0e5)
        sample(cfg, "signal")["normalization"].update(ngen=NGEN)
        with self.assertRaisesRegex(cb.ConfigError, r"sample 'signal' \(ngen normalization\).*N\(generated\) is not available"):
            cb.make_model(example(), hist_dir=self.old)
        y, _, info = self.yields(cfg, self.old)
        self.assertAlmostEqual(y["sr"]["dio"] / self.expect("dio", 1e18 * 3e-3, 2.0e6), 1., places=9)
        self.assertAlmostEqual(y["sr"]["cosmics"] / self.expect("cosmics", 1e6, 4.0e5), 1., places=9)
        self.assertAlmostEqual(y["cr"]["dio"] / self.expect("dio", 1e18 * 3e-3, 2.0e6, 80., 95., 3.), 1., places=9)
        self.assertEqual(info["samples"]["dio"]["normalization"]["source"], "config")
        # overrides: the stated number is replaced, the others stay
        y, _, _ = self.yields(cfg, self.old, **{"ngen.dio": "1e6", "generated_livetime.cosmics": "2e5", "npot_scale": "3"})
        self.assertAlmostEqual(y["sr"]["dio"] / self.expect("dio", 3e18 * 3e-3, 1e6), 1., places=9)
        self.assertAlmostEqual(y["sr"]["cosmics"] / self.expect("cosmics", 1e6, 2e5), 1., places=9)
        self.assertAlmostEqual(y["sr"]["signal"] / self.expect("signal", 3e18 * 1e-14, NGEN), 1., places=9)

    def test_stated_count_must_agree_with_a_usable_norm_tree(self):
        cfg = example()
        sample(cfg, "dio")["normalization"].update(ngen=NGEN)               # the Norm tree says NGEN as well
        y, _, info = self.yields(cfg)
        self.assertAlmostEqual(y["sr"]["dio"] / self.expect("dio", 1e18 * 3e-3, NGEN), 1., places=9)
        sample(cfg, "dio")["normalization"].update(ngen=2 * NGEN)
        with self.assertRaisesRegex(cb.ConfigError, r"sample 'dio': the stated ngen 2000000 disagrees with the Norm tree's "
                                                    r"1000000"):
            cb.make_model(cfg, hist_dir=self.dir)
        # an override is held to the same rule
        with self.assertRaisesRegex(cb.ConfigError, "disagrees with the Norm tree"):
            cb.make_model(example(), hist_dir=self.dir, **{"ngen.dio": "3e6"})
        cfg = example()
        sample(cfg, "cosmics")["normalization"].update(generated_livetime=3 * LIVETIME)
        with self.assertRaisesRegex(cb.ConfigError, "stated livetime .* disagrees with the Norm tree's"):
            cb.make_model(cfg, hist_dir=self.dir)

    def test_completeness_weight_method_and_spectrum_width(self):
        cfg = example()
        sample(cfg, "signal")["normalization"].update(ngen=NGEN)
        sample(cfg, "cosmics")["normalization"].update(generated_livetime=LIVETIME)
        sample(cfg, "dio")["normalization"].update(ngen=1.0e6, events=300)        # 100 events seen: completeness 3
        y, _, info = self.yields(cfg, self.old)
        self.assertAlmostEqual(y["sr"]["dio"] / (3 * self.expect("dio", 1e18 * 3e-3, 1e6)), 1., places=9)
        self.assertAlmostEqual(info["samples"]["dio"]["normalization"]["completeness"], 3.)
        y, _, _ = self.yields(cfg, self.old, **{"events.dio": "200"})
        self.assertAlmostEqual(y["sr"]["dio"] / (2 * self.expect("dio", 1e18 * 3e-3, 1e6)), 1., places=9)
        cfg = example()
        sample(cfg, "signal")["normalization"].update(ngen=NGEN)
        sample(cfg, "cosmics")["normalization"].update(generated_livetime=LIVETIME)
        sample(cfg, "dio")["normalization"] = {"method": "weight", "weight": 0.25, "events": 200}
        y, _, _ = self.yields(cfg, self.old)
        self.assertAlmostEqual(y["sr"]["dio"] / (0.25 * 2 * integral(SHAPES["dio"], 100., 106.)), 1., places=9)
        y, _, _ = self.yields(cfg, self.old, **{"weight.dio": "0.5", "scale.dio": "2"})
        self.assertAlmostEqual(y["sr"]["dio"] / (0.5 * 2 * 2 * integral(SHAPES["dio"], 100., 106.)), 1., places=9)
        cfg = example()
        sample(cfg, "signal")["normalization"].update(ngen=NGEN)
        sample(cfg, "cosmics")["normalization"].update(generated_livetime=LIVETIME)
        sample(cfg, "dio")["normalization"].update(ngen=1e6, spectrum_width=32.)
        y, _, _ = self.yields(cfg, self.old)
        self.assertAlmostEqual(y["sr"]["dio"] / self.expect("dio", 1e18 * 3e-3 * 32., 1e6), 1., places=9)
        cfg = example()
        sample(cfg, "dio")["normalization"].update(events=300)                    # no explicit count: refused
        self.assertIn("needs the explicit", "\n".join(cb.validate_config(cfg)))

    def test_cards_blind_workspace_groups_frozen_and_header(self):
        cfg = example(workspace=True, card_comments=["N(POT): 1.000e+18"], figure_label=["#bf{Mu2e}", "test"],
                      groups={"stat": "mcstat_*", "norms": ["cosmics_norm", "rpc_norm"]},
                      scale_params={"processes": "*", "range": [0, 100], "frozen": True})
        cfg["poi"]["reference"] = {"value": 1e-15, "label": "test"}
        cfg["channels"][0]["blind"] = [101.5, 104.0]
        cfg["uncertainties"]["lnN"][0]["group"] = "rate"
        cfg["uncertainties"]["lnN"][2]["group"] = "rate"
        cfg["uncertainties"]["params"] = [{"name": "prior", "mean": 0.0, "sigma": 0.5}]
        cfg["rate_params"][0]["frozen"] = True
        sample(cfg, "signal")["color"] = 600
        out = os.path.join(self.tmp, "v2model")
        cb.build(out, config=cfg, hist_dir=self.dir, plots=0)
        card = open(os.path.join(out, "combined.txt")).read().splitlines()
        self.assertEqual(card[0], "# Combine model written by mu2estat.config_builder")
        self.assertEqual(card[1], "# R_mue used for signal: 1.000e-15")
        self.assertEqual(card[2], "# N(POT): 1.000e+18")
        signal_events = 1e18 * 1e-14 / NGEN * integral(SHAPES["signal"], 100., 106.)
        sr, = [c for c in card if c.startswith("# Signal efficiency")]       # the cr channel has no signal
        self.assertEqual(sr, f"# Signal efficiency (sr): {signal_events / (1e18 * 1e-14):.3e}")
        self.assertIn("rate group = cosmics_norm signal_eff", card)
        self.assertIn("norms group = cosmics_norm", card)
        # frozen declared parameter, the automatic yieldScale and the scale_<process> parameters, after every other line
        freeze = [c for c in card if c.startswith("nuisance edit freeze")]
        self.assertEqual(freeze[:2], ["nuisance edit freeze dio_norm", "nuisance edit freeze yieldScale"])
        self.assertEqual(freeze[2:], [f"nuisance edit freeze scale_{p}" for p in ("cosmics", "dio", "signal")])
        self.assertTrue(card[-1].startswith("nuisance edit freeze scale_signal"))
        rp = [c for c in card if " rateParam " in c]
        order = [c.split()[0] for c in rp]
        self.assertLess(order.index("dio_norm"), order.index("yieldScale"))
        self.assertLess(order.index("yieldScale"), order.index("scale_cosmics"))
        # model.json: the blind window; the workspace of a template channel; the per-channel cards carry the header too
        summary = json.load(open(os.path.join(out, "model.json")))
        self.assertEqual(summary["channels"]["sr"]["blind"], [101.5, 104.0])
        self.assertTrue(os.path.isfile(os.path.join(out, "shapes", "sr.root")))
        import ROOT
        f = ROOT.TFile.Open(os.path.join(out, "shapes", "sr.root"))
        self.assertTrue(f.Get("w"))
        f.Close()
        self.assertEqual(open(os.path.join(out, "cr.txt")).readline().strip(), "# Combine model written by mu2estat.config_builder")
        self.assertEqual(json.load(open(os.path.join(out, "config_builder.json")))["schema"], cb.SCHEMA)

    def test_v1_config_builds_without_a_header_and_with_frozen_yield_scale(self):
        out = os.path.join(self.tmp, "v1model")
        cb.build(out, config=EXAMPLE, hist_dir=self.dir, plots=0)
        card = open(os.path.join(out, "combined.txt")).read().splitlines()
        self.assertTrue(card[0].startswith("# Combine model 'example_search'"))       # no header lines in /1 cards
        self.assertEqual(card[-1], "nuisance edit freeze yieldScale")
        self.assertFalse([c for c in card if c.startswith("# Signal efficiency") or c.startswith("# R_mue")])

    def test_poi_and_workspace_overrides(self):
        model, _ = cb.make_model(example(), hist_dir=self.dir, poi_lo="-3", poi_hi="9", workspace="1")
        self.assertEqual(model.pois["r"], (-3., 9.))
        self.assertTrue(model.workspace)


if __name__ == "__main__":
    unittest.main()
