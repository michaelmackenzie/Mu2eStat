"""Small helpers around a Combine installation."""

import glob
import os
import shutil

COMBINE_LIBRARY = "libHiggsAnalysisCombinedLimit.so"


class CombineError(RuntimeError):
    pass


_loaded = False


def library_candidates():
    """Candidate paths of the Combine library, most specific first: $COMBINE_LIBRARY, the active conda prefix, the
    directory next to the combine executable (<prefix>/bin -> <prefix>/lib), then LD_LIBRARY_PATH entries."""
    paths = []
    explicit = os.environ.get("COMBINE_LIBRARY")
    if explicit:
        paths.append(explicit if explicit.endswith(".so") else os.path.join(explicit, COMBINE_LIBRARY))
    dirs = []
    if os.environ.get("CONDA_PREFIX"):
        dirs.append(os.path.join(os.environ["CONDA_PREFIX"], "lib"))
    exe = shutil.which("combine")
    if exe:
        base = os.path.dirname(os.path.dirname(os.path.realpath(exe)))
        dirs += [os.path.join(base, "lib"), os.path.join(base, "lib64")]
    dirs += [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    for d in dirs:
        paths.append(os.path.join(d, COMBINE_LIBRARY))
    return list(dict.fromkeys(paths))


def find_library():
    """Path of the Combine library of the active installation, or None."""
    for path in library_candidates():
        if os.path.isfile(path):
            return path
    return None


def load_library():
    """Load the Combine library into ROOT (needed for RooMultiPdf envelopes)."""
    global _loaded
    if _loaded:
        return
    import ROOT
    path = find_library()
    # an explicit path first; the bare name last, in case the dynamic loader finds it (LD_LIBRARY_PATH, rpath)
    if path and ROOT.gSystem.Load(path) >= 0 or ROOT.gSystem.Load(COMBINE_LIBRARY) >= 0:
        _loaded = True
        return
    raise CombineError(f"Unable to load {COMBINE_LIBRARY} (looked in: {', '.join(library_candidates()) or 'nowhere'}): "
                       "activate the Combine environment (see env/README.md) or set COMBINE_LIBRARY")


def read_limits(path):
    """Rows of a Combine output's 'limit' tree as dicts (e.g. higgsCombine.<name>.AsymptoticLimits.mH120.root)."""
    import ROOT
    f = ROOT.TFile.Open(path)
    if not f or f.IsZombie():
        raise CombineError(f"Unable to open {path}")
    t = f.Get("limit")
    if not t:
        raise CombineError(f"No limit tree in {path}")
    names = [b.GetName() for b in t.GetListOfBranches()]
    rows = [{n: getattr(entry, n) for n in names} for entry in t]
    f.Close()
    return rows


def asymptotic_limits(path):
    """{quantile: limit} from an AsymptoticLimits output (quantile -1 is the observed limit)."""
    return {round(float(r["quantileExpected"]), 3): float(r["limit"]) for r in read_limits(path)}
