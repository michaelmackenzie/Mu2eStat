# From a new dataset to limits and models

The chain has three steps. The first runs in muse (or pyenv), the other two in the Mu2eStat environment. The steps
exchange only ROOT files and JSON.

```
EventNtuple dataset ──(1) Mu2eEvtAna, muse──▶ histogram files ──(2) builder──▶ Combine model ──(3) task──▶ result JSON
                                               Ana/Hist/<set>/...   mu2ecombine    cards, shapes     limits, significance, scans
```

## 0. Set up

Step 1 needs a muse work directory with Mu2eEvtAna (its README has the build). Steps 2 and 3 need only the release:

```bash
source <release>/setup_mu2estat.sh      # in a fresh shell: no muse, setupmu2e or pyenv
python -m mu2estat env                  # ok: True
python -m mu2estat list                 # the tasks
```

The release directory is given to you by whoever installed it; it holds `setup_mu2estat.sh`, `MANIFEST.txt` (the
Combine, ROOT and Mu2eStat versions) and `share/mu2estat/` (these docs, README, `examples/`).
Builders that use `mu2ecombine.mu2e_physics` read `Mu2ePhysics.C` from a Mu2eEvtAna clone: set `MU2EEVTANA_DIR` to one
(see the README).

## 1. Histogram a new dataset (muse)

In the muse work directory, after `mu2einit` and `muse setup`:

```bash
# file list for the ntuple dataset (needs a metacat login), then histograms
python Mu2eEvtAna/scripts/make_file_lists.py <ntuple dataset>
root.exe -q -b 'Mu2eEvtAna/scripts/make_histograms.C(1, "my_files.txt", 1, "cnv_ana", 4, 1e6, "mytag", "", "my_selections.json")'
```

The selections (cuts, sets, control regions) are a JSON file; start from
`Mu2eEvtAna/data/selections/run1a_mumem_example.json`, and see the "Configurable selection sets" section of the Mu2eEvtAna
README. `python Mu2eEvtAna/python/selection_config.py my_selections.json` validates a file without ROOT.

To test a tighter cut on an existing set without re-running Mu2eEvtAna, re-fill the set from its per-event tree and get the
limit: [selection_test.md](selection_test.md). To search for the cuts instead of testing one, see [optimize.md](optimize.md).

The output is `<Analyzer>.<function>.<tag>.m<mode>.root`, with the histograms under `Ana/Hist/<type>_<set>/` and the
normalization counts (N(gen), livetime) in the `Norm` tree. Use one file per sample (signal, each background). Copy them to
a directory visible from the Mu2eStat shell (for example under `/exp/mu2e/data/users/$USER`).
Check the `Norm` tree flags (`ngen_ok`, `live_ok`) before using a sample: a count that is not available is never replaced by
the entry count.

## 2. Build a model

A *builder* is a Python file with `build(outdir, **params) -> model directory`. It reads histograms with
`mu2ecombine.Mu2eEvtAnaFile`, normalizes samples (`Sample.from_ngen`, `Sample.from_livetime`, see
[mu2ecombine.md](mu2ecombine.md)), declares channels, processes and uncertainties, and writes the cards:

```python
import mu2ecombine as mc

def build(outdir, hist_files="", window_lo=95., window_hi=105., **_):
    ...
    model = mc.Model("my_search", poi_range=(0, 50))
    ch = model.channel("sr", mc.observable("p", window_lo, window_hi, bin_width=0.5))
    ch.add("signal", signal_th1, signal=True); ch.add("bkg", bkg_th1)
    model.lnN("bkg_norm", 1.2, processes="bkg")
    model.write(outdir); return outdir
```

`examples/evtana_counting.py` is a complete one-channel builder that reads Mu2eEvtAna histogram files. **Its normalizations
are illustrative**: replace them with ones derived from your samples' `Norm` counts before quoting a result.
`examples/toy_builder.py` needs no input files (use it to check the installation).

Most analyses need no builder code at all: `--builder mu2estat.config_builder` reads a JSON config (channels, samples with
`ngen`/`livetime` normalization, uncertainties) and takes study knobs as flat overrides (`scale.cosmics=1.2`, `enable.rpc=1`,
`livetime_scale=2`). See [config_builder.md](config_builder.md).

```bash
python -m mu2estat build --builder my_builder.py --param hist_files=sig.root,dio.root --param window_lo=100 --out out/model
python -m mu2estat describe limits          # parameters and metrics of a task
```

`model.mc_stats(auto=True)` turns on Combine's autoMCStats; it is off by default.

**Look at the figures.** The build writes `<out>/figures/*.png` (the config builder: `<ch>_overview.png`, the whole histogram
range with the fit window marked and MC error bars; `<ch>_prefit.png`, ...) and lists them in its result. Check them before
running anything: a background that is one MC event in the window, a window on the edge of a distribution, or a missing
sample is obvious in a plot and invisible in the yields. After a fit, the `fit_diagnostics` task adds post-fit stacks and
the nuisance pulls.

## 3. Run the studies

```bash
python -m mu2estat run limits       --builder my_builder.py --build-param hist_files=sig.root,dio.root --out out/limits --json out/limits.json
python -m mu2estat run significance --model out/model --param signal_strength=5 --json out/sig.json
python -m mu2estat run livetime_scan --builder my_builder.py --build-param hist_files=sig.root,dio.root --param scales=0.5,1,2 --out out/lt
```

The tasks (limits, significance, exposure scan, fit-range scan, bias test, envelope scan, nuisance comparison) are listed in
the README. Each writes `result.json` with `status`, `files` and flat metrics in `metadata` (for example `limit_exp_0`).
Combine runs as one-thread subprocesses with logs in `<out>/logs`; keep `jobs` small on shared nodes.

## 4. From an agent or a workflow

`python -m mu2estat.mcp` is an MCP server with the same tasks (README, "MCP server") and a Mu2eBO kit ("statkit"): a Mu2eBO
study can vary builder parameters such as the fit window and read `limit_exp_0` as its objective. Hand it the histogram files
from step 1 through the builder's parameters.

## Troubleshooting

| Symptom | Cause |
|---|---|
| ROOT or `combine` crashes on import or start | the shell has muse, `setupmu2e` or pyenv set up: use a fresh shell |
| `Value X is outside the default range` in AsymptoticLimits | a ROOT newer than 6.36 in the environment: use the release as built |
| builder cannot find `Mu2ePhysics.C` | set `MU2EEVTANA_DIR` (a Mu2eEvtAna clone) or `MU2E_PHYSICS_HEADER` |
| `status: error` with a Combine message | read `<out>/logs/*.log` (the first line is the Combine command line) |
