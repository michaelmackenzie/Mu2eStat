"""Reading Mu2eEvtAna histogram files and normalizing MC samples. Histograms are returned as detached TH1D copies.

    f = Mu2eEvtAnaFile("ConvAna.cnv_ana.dio00b1s5r0101.m1.root")
    h = f.hist("trk_40/obs")                       # Ana/Hist/trk_40/obs
    up, down = f.variation("Scale", set=40)        # Ana/Hist/sys_40/obs_1, obs_2

    dio = Sample(f, weight=npot * rate / ngen, expected_events=9368976)
    h = dio.hist("trk_40/obs")                     # normalized to expected events

    dio = Sample.from_ngen(f, npot * rate)         # N(generated) from the file's Norm tree (subrun counts)
    cry = Sample.from_livetime(f_cry, exposure_s)  # cosmic livetime from the Norm tree, exposure in seconds

Histograms from any other file can be read with ROOT directly (ROOT.TFile(path).Get(name)).
"""

import os
import re
import warnings

from .hist import copy, is_th1


class InputError(RuntimeError):
    pass


_open_files = {}


def open_root_file(path):
    import ROOT
    f = _open_files.get(path)
    if f is None or not f.IsOpen():
        if "://" not in path and not os.path.exists(path):
            raise InputError(f"Input file not found: {path}")
        f = ROOT.TFile.Open(path, "READ")
        if not f or f.IsZombie():
            raise InputError(f"Unable to open {path}")
        _open_files[path] = f
    return f


#-----------------------------------------------------------------------------------------------------------------------
# Mu2eEvtAna systematic variations: names and histogram indices from Mu2eEvtAna/inc/Systematics.hh

def systematics_header_candidates():
    """Where Systematics.hh is looked for, in order: $MU2E_SYSTEMATICS_HEADER (the file), $MU2EEVTANA_DIR/inc, the layout
    this package had inside Mu2eEvtAna (combine/mu2ecombine -> inc), and a Mu2eEvtAna clone next to this repository."""
    here = os.path.dirname(os.path.abspath(__file__))
    tail = os.path.join("inc", "Systematics.hh")
    paths = [os.environ.get("MU2E_SYSTEMATICS_HEADER", "")]
    if os.environ.get("MU2EEVTANA_DIR"):
        paths.append(os.path.join(os.environ["MU2EEVTANA_DIR"], tail))
    paths += [os.path.join(here, "..", "..", tail), os.path.join(here, "..", "..", "Mu2eEvtAna", tail)]
    return [os.path.normpath(p) for p in paths if p]


def systematics_header():
    candidates = systematics_header_candidates()
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0] if candidates else ""


_systematics = None


def mu2eevtana_systematics():
    """Mapping name -> (up index, down index) of the Mu2eEvtAna systematic histograms (sys_<set>/obs_<index>), read
    from the Sys_t enum of Systematics.hh (k<Name>Up = <index>, k<Name>Down = <index>)."""
    global _systematics
    if _systematics is None:
        path = systematics_header()
        if not os.path.exists(path):
            raise InputError("Mu2eEvtAna systematics header (inc/Systematics.hh) not found; set MU2EEVTANA_DIR to a Mu2eEvtAna "
                             "clone or MU2E_SYSTEMATICS_HEADER to the file. Looked in: "
                             + ", ".join(systematics_header_candidates()))
        with open(path) as f:
            text = f.read()
        found = {}
        for name, side, index in re.findall(r"\bk(\w+?)(Up|Down)\s*=\s*(\d+)", text):
            found.setdefault(name, {})[side] = int(index)
        _systematics = {name: (d["Up"], d["Down"]) for name, d in found.items() if "Up" in d and "Down" in d}
    return _systematics


class Mu2eEvtAnaFile:
    """A Mu2eEvtAna histogram file: histograms under <top>/Hist, the normalization tree <top>/data/Norm.

    hist("trk_40/obs") reads <top>/Hist/trk_40/obs; a path starting with '/' is taken from the file's top level.
    """

    def __init__(self, path, top="Ana"):
        self.path = str(path)
        self.top = top

    def hist(self, path):
        full = path[1:] if path.startswith("/") else f"{self.top}/Hist/{path}"
        h = open_root_file(self.path).Get(full)
        if not h:
            raise InputError(f"'{full}' not found in {self.path}")
        if not is_th1(h):
            raise InputError(f"'{full}' in {self.path} is not a 1D histogram")
        return copy(h, name=path.replace("/", "_"))

    def variation(self, name, set, hist="obs"):
        """(up, down) histograms of the Mu2eEvtAna systematic `name` (e.g. 'Scale') for selection `set`."""
        known = mu2eevtana_systematics()
        if name not in known:
            raise InputError(f"Unknown Mu2eEvtAna systematic '{name}' (defined: {', '.join(sorted(known))})")
        up, down = known[name]
        return self.hist(f"sys_{set}/{hist}_{up}"), self.hist(f"sys_{set}/{hist}_{down}")

    def events_seen(self):
        """Total events the analyzer processed (sum of nseen over the Norm tree entries), or None without the tree."""
        tree = open_root_file(self.path).Get(f"{self.top}/data/Norm")
        if not tree:
            return None
        return sum(int(entry.nseen) for entry in tree)

    def norm(self):
        """The file's Norm tree summed over its entries, as a :class:`NormCounts` (None without the tree)."""
        tree = open_root_file(self.path).Get(f"{self.top}/data/Norm")
        if not tree:
            return None
        names = {b.GetName() for b in tree.GetListOfBranches()}
        counts = NormCounts(nentries=int(tree.GetEntries()))
        for entry in tree:
            counts.nseen += int(entry.nseen)
            counts.nntuple += int(entry.nntuple)
            for name in ("ngen", "nproc"):
                if name in names:
                    setattr(counts, name, getattr(counts, name) + int(getattr(entry, name)))
            if "livetime" in names:
                counts.livetime += float(entry.livetime)
            # a quantity is available only if every entry says so; a file made before the flags existed has none
            for flag in ("ngen_ok", "proc_ok", "live_ok"):
                ok = flag in names and int(getattr(entry, flag)) == 1
                setattr(counts, flag, getattr(counts, flag) and ok)
        return counts

    def generated(self, allow_missing_events=False):
        """N(generated) of the events this file's histograms were filled from.

        The Norm tree's N(gen) covers the input files read; if only part of their entries was processed it is scaled by
        nseen / nntuple. Raises InputError when N(gen) is unavailable (ntuples without a subrun tree, or samples without
        a generation count, e.g. off-spill cosmics) or when the subrun tree counts more processed events than the
        ntuple has (events may be missing, so the selected yield would be biased low) unless allow_missing_events.
        Nothing is estimated: supply the weight yourself in those cases."""
        counts = self._norm_for("N(generated)")
        if not counts.ngen_ok:
            raise InputError(f"{self.path}: N(generated) is not available (Norm ngen_ok = 0: the input ntuples have no "
                             "subrun tree or no genEventCount); give the weight explicitly")
        counts.check_complete(self.path, allow_missing_events)
        return counts.ngen * counts.fraction_seen()

    def livetime(self, allow_missing_events=False):
        """Cosmic livetime [s] of the events this file's histograms were filled from; see :meth:`generated`."""
        counts = self._norm_for("cosmic livetime")
        if not counts.live_ok:
            raise InputError(f"{self.path}: the cosmic livetime is not available (Norm live_ok = 0: no subrun tree, or "
                             "the sample has no livetime product); give the weight explicitly")
        counts.check_complete(self.path, allow_missing_events)
        return counts.livetime * counts.fraction_seen()

    def _norm_for(self, what):
        counts = self.norm()
        if counts is None:
            raise InputError(f"{self.path}: {what} is needed but the file has no Norm tree")
        if counts.nntuple <= 0 or counts.nseen <= 0:
            raise InputError(f"{self.path}: the Norm tree reports no events seen")
        return counts

    def __repr__(self):
        return f"Mu2eEvtAnaFile('{self.path}')"


class NormCounts:
    """Mu2eEvtAna Norm tree entries summed (see Mu2eEvtAnaFile.norm); ``*_ok`` are true only if true in every entry."""

    def __init__(self, nentries=0):
        self.nentries = nentries
        self.nseen = self.nntuple = self.ngen = self.nproc = 0
        self.livetime = 0.
        self.ngen_ok = self.proc_ok = self.live_ok = True

    def fraction_seen(self):
        """Fraction of the input files' entries that were processed (1 unless only part of them was)."""
        return self.nseen / self.nntuple

    def check_complete(self, path, allow_missing_events=False):
        if not self.proc_ok and not allow_missing_events:
            raise InputError(f"{path}: the subrun tree's processed-event count differs from the ntuple entries, or is "
                             "unavailable (Norm proc_ok = 0): events may be missing from the input. Check the inputs, "
                             "or pass allow_missing_events=True to accept it")


class Sample:
    """A Mu2eEvtAna file with a per-event normalization.

    weight:          per-MC-event weight (e.g. exposure x rate / N(generated)); 1 for data
    expected_events: events in the full dataset; when given, histograms are also scaled by expected / events seen
                     (from the file's Norm tree), correcting for a partially processed dataset
    file:            a path or a Mu2eEvtAnaFile
    """

    def __init__(self, file, weight=1., expected_events=None, name=None):
        self.file = file if isinstance(file, Mu2eEvtAnaFile) else Mu2eEvtAnaFile(file)
        self.name = name or os.path.basename(self.file.path)
        self.base_weight = float(weight)
        self.expected_events = expected_events
        self._completeness = None

    @property
    def completeness(self):
        if self.expected_events is None:
            return 1.
        if self._completeness is None:
            seen = self.file.events_seen()
            if seen is None:
                raise InputError(f"{self.name}: 'expected_events' is set but {self.file.path} has no Norm tree")
            if seen <= 0:
                raise InputError(f"{self.name}: the Norm tree reports no events seen")
            self._completeness = float(self.expected_events) / seen
            if self._completeness < 1. - 1e-9:
                warnings.warn(f"{self.name}: {seen} events seen but {self.expected_events:.0f} expected; the input "
                              "processed more events than the dataset has, check expected_events")
        return self._completeness

    @property
    def weight(self):
        """Weight applied to the histograms: weight x completeness."""
        return self.base_weight * self.completeness

    def hist(self, path):
        h = self.file.hist(path)
        h.Scale(self.weight)
        return h

    def variation(self, name, set, hist="obs"):
        """Normalized (up, down) Mu2eEvtAna systematic histograms (see Mu2eEvtAnaFile.variation)."""
        up, down = self.file.variation(name, set, hist)
        up.Scale(self.weight)
        down.Scale(self.weight)
        return up, down

    @classmethod
    def from_ngen(cls, file, scale, allow_missing_events=False, name=None):
        """A sample weighted by ``scale / N(generated)``, N(generated) taken from the file's Norm tree.

        ``scale`` is the expected number of events if every generated event were kept (e.g. N(POT) x rate), so the
        histograms come out in expected events. Partial processing is accounted for (see Mu2eEvtAnaFile.generated), so
        do not also pass ``expected_events``."""
        f = file if isinstance(file, Mu2eEvtAnaFile) else Mu2eEvtAnaFile(file)
        return cls(f, weight=float(scale) / f.generated(allow_missing_events), name=name)

    @classmethod
    def from_livetime(cls, file, exposure, allow_missing_events=False, name=None):
        """A sample weighted by ``exposure / livetime``, the simulated cosmic livetime [s] taken from the Norm tree.

        ``exposure`` is the live time to normalize to, in seconds. Split samples (target, outside, ...) each have their
        own livetime: make one Sample per part and add the histograms."""
        f = file if isinstance(file, Mu2eEvtAnaFile) else Mu2eEvtAnaFile(file)
        return cls(f, weight=float(exposure) / f.livetime(allow_missing_events), name=name)

    def __repr__(self):
        return f"Sample('{self.name}', weight={self.base_weight:.4g})"
