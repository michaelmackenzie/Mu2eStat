"""Sample.from_ngen / from_livetime and Mu2eEvtAnaFile.generated/livetime on synthetic Mu2eEvtAna files."""

import array
import os
import sys
import tempfile
import unittest

import ROOT

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mu2ecombine as mc  # noqa: E402

FULL = ("ngen", "nntuple", "nseen", "nproc", "proc_ok", "ngen_ok", "live_ok")


def write_file(path, entries, flags=True):
    """A Mu2eEvtAna-like file: Ana/Hist/h (10 events in bin 1) and Ana/data/Norm with one entry per dict in entries.

    flags=False writes the Norm tree of an older Mu2eEvtAna (no nproc/livetime/*_ok branches)."""
    f = ROOT.TFile(path, "RECREATE")
    f.mkdir("Ana").mkdir("Hist")
    f.mkdir("Ana/data")
    f.cd("Ana/Hist")
    h = ROOT.TH1D("h", "", 4, 0., 4.)
    h.Sumw2()
    h.SetBinContent(1, 10.)
    h.SetBinError(1, 10.**0.5)
    h.Write()
    f.cd("Ana/data")
    tree = ROOT.TTree("Norm", "Normalization information")
    names = ["ngen", "nntuple", "nseen"] + (["nproc", "proc_ok", "ngen_ok", "live_ok"] if flags else [])
    buffers = {n: array.array("q", [0]) for n in names}
    for n in names:
        tree.Branch(n, buffers[n], f"{n}/L")
    live = array.array("d", [0.])
    if flags:
        tree.Branch("livetime", live, "livetime/D")
    for e in entries:
        for n in names:
            buffers[n][0] = int(e.get(n, 0))
        live[0] = float(e.get("livetime", 0.))
        tree.Fill()
    tree.Write()
    f.Close()


def entry(**kw):
    base = dict(ngen=1000, nntuple=200, nseen=200, nproc=200, proc_ok=1, ngen_ok=1, live_ok=0, livetime=0.)
    base.update(kw)
    return base


class NormSampleTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.n = 0

    def make(self, entries, flags=True):
        self.n += 1
        path = os.path.join(self.dir.name, f"f{self.n}.root")
        write_file(path, entries, flags)
        return path

    def test_ngen_weight(self):
        s = mc.Sample.from_ngen(self.make([entry()]), scale=5.)
        self.assertAlmostEqual(s.weight, 5. / 1000)
        self.assertAlmostEqual(s.hist("h").GetBinContent(1), 10. * 5. / 1000)

    def test_partial_processing_scales_ngen(self):
        s = mc.Sample.from_ngen(self.make([entry(nseen=50)]), scale=5.)  # a quarter of the entries processed
        self.assertAlmostEqual(s.weight, 5. / 250)

    def test_entries_are_summed(self):
        s = mc.Sample.from_ngen(self.make([entry(), entry(ngen=500, nntuple=100, nseen=100, nproc=100)]), scale=1.)
        self.assertAlmostEqual(s.weight, 1. / 1500)

    def test_livetime_weight(self):
        path = self.make([entry(live_ok=1, livetime=400.)])
        s = mc.Sample.from_livetime(path, exposure=100.)
        self.assertAlmostEqual(s.weight, 0.25)

    def test_unavailable_ngen_raises(self):
        with self.assertRaises(mc.InputError):
            mc.Sample.from_ngen(self.make([entry(ngen_ok=0, ngen=0)]), scale=1.)

    def test_one_entry_unavailable_makes_it_unavailable(self):
        with self.assertRaises(mc.InputError):
            mc.Sample.from_ngen(self.make([entry(), entry(ngen_ok=0, ngen=0)]), scale=1.)

    def test_livetime_unavailable_raises(self):
        with self.assertRaises(mc.InputError):
            mc.Sample.from_livetime(self.make([entry(live_ok=0)]), exposure=1.)

    def test_old_norm_tree_without_flags_raises(self):
        # an older Mu2eEvtAna wrote ngen = the entry count: that must not be used as N(gen)
        path = self.make([dict(ngen=200, nntuple=200, nseen=200)], flags=False)
        with self.assertRaises(mc.InputError):
            mc.Sample.from_ngen(path, scale=1.)
        with self.assertRaises(mc.InputError):
            mc.Sample.from_livetime(path, exposure=1.)

    def test_missing_events_raise_unless_allowed(self):
        path = self.make([entry(proc_ok=0)])
        with self.assertRaises(mc.InputError):
            mc.Sample.from_ngen(path, scale=1.)
        self.assertAlmostEqual(mc.Sample.from_ngen(path, scale=1., allow_missing_events=True).weight, 1. / 1000)

    def test_no_norm_tree_raises(self):
        path = os.path.join(self.dir.name, "plain.root")
        f = ROOT.TFile(path, "RECREATE")
        f.Close()
        with self.assertRaises(mc.InputError):
            mc.Sample.from_ngen(path, scale=1.)


if __name__ == "__main__":
    unittest.main()
