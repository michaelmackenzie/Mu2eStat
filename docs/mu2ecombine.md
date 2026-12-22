# mu2ecombine

Build [Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) models for Mu2e analyses in Python, from
ROOT histograms and RooFit PDFs. You describe channels, processes, and uncertainties in a short script. The package
writes ordinary Combine datacards and shape files, and Combine does all of the statistics.

```python
import mu2ecombine as mc

p = mc.observable("p", 100, 110, bin_width=0.2, title="p [MeV/c]")   # a RooRealVar with its binning
model = mc.Model("bnv", poi_range=(0, 50))
sr = model.channel("sr", p, blind=(102, 106))
sr.add("signal", mc.Fit("dscb", signal_th1), signal=True)
sr.add("dio", dio_th1)                                                # a TH1 is a binned template
sr.add("cosmic", mc.Template(cosmic_sr, shape=[cosmic_sr, cosmic_cr]))
model.lnN("lumi", 1.1, processes="!cosmic")
model.shape_shift("pscale", shift=0.1)                                # momentum scale, every MC shape
model.write("output/bnv", plots=True)
```

Then, in `output/bnv`, run the commands from `commands.sh`, or any other Combine command:

```bash
text2workspace.py combined.txt -o model.root -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel --PO 'map=sr/signal:r[1,0,50]'
combine -M AsymptoticLimits model.root -t -1
```

## Environment

The package needs PyROOT, numpy, and scipy; building envelopes and running Combine also need a Combine installation.
Use the Combine conda environment described in `env/README.md` (ROOT, Combine, uproot and matplotlib in one prefix),
with `PATH` pointing at its `bin`. The Combine library is found from `$COMBINE_LIBRARY`, the active conda prefix, the
directory next to the `combine` executable, or `LD_LIBRARY_PATH`, in that order. Put the repository root on
`PYTHONPATH` (or `pip install -e .`).

## Inputs

Histograms are ROOT `TH1`s, from any file or built in memory; a list of TH1s is summed. The package copies its inputs
(as detached `TH1D`s), so closing your files afterwards is safe. MC statistical uncertainties are taken from the bin errors.

```python
f = mc.Mu2eEvtAnaFile("ConvAna.cnv_ana.dio00b1s5r0101.m1.root")
h = f.hist("trk_20/obs")                       # Ana/Hist/trk_20/obs, as a TH1D
up, down = f.variation("Scale", set=20)        # Ana/Hist/sys_20/obs_1, obs_2 (names from inc/Systematics.hh, found via $MU2EEVTANA_DIR or $MU2E_SYSTEMATICS_HEADER, else a sibling Mu2eEvtAna clone)

dio = mc.Sample(f, weight=npot * rate / n_generated, expected_events=9368976)
h = dio.hist("trk_20/obs")                     # weighted, and scaled by expected / seen events (Norm tree)
up, down = dio.variation("Scale", set=20)

h = ROOT.TFile("any.root").Get("dir/name")     # any TH1 works directly
```

### Normalization from the Norm tree

Mu2eEvtAna writes N(generated), the processed-event count and the cosmic livetime to `Ana/data/Norm`, read from the input
ntuples' subrun trees (MDC2025bi and later; MDC2025au ntuples have none). Two constructors use them:

```python
dio = mc.Sample.from_ngen(f, npot * rate)           # weight = npot * rate / N(generated)
cry = mc.Sample.from_livetime(f_cry, exposure_s)    # weight = exposure [s] / simulated cosmic livetime [s]
```

- Counts are summed over the Norm entries (thread merges) and scaled by `nseen / nntuple` when only part of the input
  entries was processed, so do not also pass `expected_events`.
- **Nothing is estimated.** If the count is unavailable (`ngen_ok` / `live_ok` = 0: no subrun tree, a sample without a
  generation count such as off-spill cosmics, a sample without a livetime product, or a Norm tree from an older
  Mu2eEvtAna) an `InputError` is raised: give the weight explicitly with `Sample(f, weight=...)`.
- If the subrun tree counts a different number of processed events than the ntuple has entries (`proc_ok` = 0, events
  may be missing from the input) it also raises, unless `allow_missing_events=True`.
- Split cosmic samples have a livetime per part: one `Sample.from_livetime` each, then add the histograms.
- `f.norm()`, `f.generated()` and `f.livetime()` give the underlying numbers.

Keep the dataset definitions of an analysis in their own module and import it, e.g. a dict of `Sample`s. Shared
constants come from `plotter/physics/Mu2ePhysics.C`: `mc.mu2e_physics.run1a.npot`.

Ordinary TH1 methods (`Add`, `Scale`, `Rebin`) work as usual. A few helpers return new TH1Ds:

| Helper | Result |
|---|---|
| `mc.rebin_to(h, edges)` | Bins merged into `edges`, which must be edges of `h` (an error otherwise, never an approximation). |
| `mc.total([h1, h2])` | Sum. |
| `mc.transformed(h, shift=, stretch=, about=)` | x -> about + (x - about)(1 + stretch) + shift, contents redistributed. |
| `mc.rebin2_to(h2, xedges, yedges)`, `mc.unroll(h2)`, `mc.roll(h1, xedges, yedges)`, `mc.transformed2(h2, axis, ...)` | The 2D versions (see [2D observables](#2d-observables)). |
| `mc.convolved(truth, response, edges)` | A truth spectrum smeared by a response histogram (x_reco - x_true). |
| `mc.replace_tail(h, x, reference)` | Bins above x take the shape of `reference`, keeping h's content there. |

## Channels

```python
p = mc.observable("p", lo, hi, bin_width=w, title="p [MeV/c]")      # or bins=, or edges=
ch = model.channel(name, p, data=None, blind=None)
```

- The observable is a `RooRealVar`; its binning is the channel binning. `mc.observable` is a shortcut for building one
  and calling `setBins`/`setBinning`, so you can pass your own instead. Build your RooFit PDFs on the same variable.
- Channels may share an observable. Observables with the same name must have the same range and binning.
- Input histograms are rebinned to the channel automatically. Their bin edges must include the channel's edges.
- `data`: a TH1 of observed data. By default the data is the Asimov background expectation.
- `blind`: a (lo, hi) window that envelope fits exclude. It is also drawn on the figures.

## 2D observables

A channel on two observables, e.g. momentum and time, takes a tuple of two `RooRealVar`s:

```python
p = mc.observable("p", 100, 110, bin_width=0.5, title="p [MeV/c]")
t = mc.observable("t", 450, 1650, bin_width=100., title="t [ns]")
ch = model.channel("sr", (p, t), data=None)        # data: a TH2
```

- The channel is binned and unrolled into one dimension: global bin `k = iy * nx + ix` (x fastest), so the templates in
  `shapes/<channel>.root` are TH1s of `nx * ny` bins, and Combine sees an ordinary binned channel. `model.json` records the
  axes and the unrolling of each 2D channel (`observable.axes`, `observable.unroll`).
- A TH2 (or a list of TH2s, or a `Template` of TH2s with `variations=` and `shape=`) is a process template. It is
  rebinned to the two binnings like a TH1 and keeps the correlation between the observables. The data may be a TH2.
- `Product(x_shape, y_shape, rate=None)` builds a factorized shape, rate x outer(f_x, f_y), from two 1D shapes that are
  each a TH1 (or a list), a `Template`, or a `Fit` on that axis's observable. A `Fit` is fit in 1D and used binned. The
  rate is a number, a TH1/TH2 (its integral in the channel range), or by default the x component's rate. Variations of
  a component (`Template` variations, `Fit` variations and `nuisances=`) vary that axis with the other nominal. The
  figures show each `Fit` component (`ChannelResult.components`).
- `model.shape_shift(..., axis="p")` shifts or stretches along one observable, for TH2 templates (every slice) and for the
  `Product` component on that axis. `axis` is required in a 2D channel. In a 1D channel it must name the channel's
  observable, or the shift is skipped there, so one `shape_shift(..., axis="p")` covers 1D `p` channels and 2D `(p, t)`
  channels.
- Figures (`write(..., plots=True)`, `fit_process`): the expected stack of each projection (`<channel>_prefit_<axis>`),
  the 1D fit of each `Fit` component (`<channel>_<process>_<axis>_fit`), and the 2D template of each process
  (`<channel>_<process>_2d`). The post-fit figures (`python3 -m mu2ecombine.plots fitDiagnostics.<name>.root`) draw the
  projections of the unrolled shapes on each observable, with quadrature-summed bin errors (the bin-to-bin
  correlations are not known) and no blind window.

Not supported yet: a top-level `Fit`, `Pdf` or `Envelope` process in a 2D channel (use it as a `Product` component),
`narrow_model` of a 2D channel, and workspace (unbinned or continuous) PDFs in two dimensions.

## Processes: shape and rate

`ch.add(name, shape, signal=False, poi=None, title=None)`, where `shape` is one of:

| Shape | Use |
|---|---|
| `th1` or `[th1s]` | Binned template. The rate is its integral in the channel range. |
| `Template(th1, shape=[cr1, cr2])` | Rate from `th1`, shape from other histograms (control regions, merged selections). |
| `Fit(function, th1, rate=None, order=, params=, fit_range=)` | A PDF fit to the MC histogram, then frozen. `function` is any `RooAbsPdf` built on the channel observable, or a predefined name. The rate defaults to the histogram integral. `fit_range=(lo, hi)` may extend beyond the channel, in whole channel bins: the function is fit there and truncated to the channel (rate still the channel's); not for `chebychev`/`bernstein`, which map the observable range. |
| `Fit(..., binned=True)` | The fitted function used as a binned template, to smooth sparse MC. The rate's MC uncertainty is kept. |
| `Pdf(roo_pdf, rate, norm=None)` | Any `RooAbsPdf`, used as is. Its free parameters float in Combine; constrain them with `model.param`. |
| `Product(x_shape, y_shape, rate=None)` | A factorized 2D shape for a channel on two observables (see [2D observables](#2d-observables)). |
| `Envelope(families=, absorbs=[...])` | Data-driven background: function families fit to the data outside the blind window, then discrete profiling (`RooMultiPdf`). `absorbs` lists the MC processes it replaces. On Asimov data a function is accepted if p(χ² + ndof, ndof) > `chisq_p_min` (a correct shape has χ² ≈ 0 there). |

Predefined names for `Fit` build ordinary RooFit PDFs: `gauss`, `cb`, `dscb` (`RooCrystalBall`), `landau_cb` (Landau core with
power-law tails, as in Combine's `RooLandauCB`), `exponential`, `power`, `chebychev`, `bernstein`, `exp_poly`, `endpoint`, and `uniform` (see `mu2ecombine/pdfs.py`). Their starting values come
from the histogram, and `params={name: value | (init, lo, hi)}` overrides them. Gaussian cores are Crystal Balls with far
tails, because Combine treats a top-level `RooGaussian` process PDF as a constraint term.

For your own shape, build it in RooFit, e.g. `ROOT.RooGenericPdf("rmc", "pow(p - x0, a) * exp(-l * p)",
ROOT.RooArgList(p, x0, a, l))`. `Fit` fits its non-constant parameters to the histogram and freezes them; constant
parameters stay as you set them.

A channel whose processes are all binned is written as TH1 shapes. Any other channel becomes a `RooWorkspace`, with its
templates stored as `RooDataHist` on the channel observable. `Model(..., workspace=True)` (or `channel(...,
workspace=True)`) writes template channels as workspaces too. Combine maps TH1 shapes to its own observable
(`CMS_th1x`), so only a workspace model can generate data, e.g. `combine -M GenerateOnly --saveToys`, that a PDF model
of the same channel fits with `--toysFile`.

`model.write(outdir, shapes=False)` writes counting cards (no `shapes/` directory or `shapes` lines) for a model of
one-bin channels with only log-normal uncertainties, e.g. a cut-and-count version of a shape model. Convert its shape
uncertainties to `lnN` (k_up, k_down) from the up/down yields in the bin first.

## Uncertainties

| Call | Effect |
|---|---|
| `model.lnN(name, 1.1)` or `model.lnN(name, (k_up, k_down))` | Log-normal rate uncertainty. |
| `Template(h, variations={name: (up, down)})` | Shape and rate from up/down histograms, e.g. Mu2eEvtAna `sys_<set>` variations. |
| `variations={name: (up, down, "shape_only")}` | Up/down normalized to the nominal rate. |
| `variations={name: (up, down, "rate")}` | Only the change in integral, as an asymmetric log-normal. |
| `Fit(..., variations={name: (up, down)})` | The function is refit to up and down, so its parameters move with the nuisance. The rate change is included unless the mode is `"shape_only"`. |
| `Fit(..., nuisances={name: {"mean": 0.05, "sigma": "10%"}})` | A nuisance shifting fitted parameters (absolute, or relative with `%`). For your own PDF, use its RooRealVar names. |
| A nuisance inside your PDF | Put a `RooRealVar` named after the nuisance into your PDF and declare it with `model.param(name, 0, 1)` (or use the name of another nuisance in the model). `Fit` holds it during the fit, and it floats in Combine. |
| `Pdf(..., variations={name: (k_up, k_down)})` | Rate factors, or up/down histograms used for their integrals. |
| `model.shape_shift(name, shift=, stretch=)` | Generated up/down shapes (x shifted, or stretched about the peak) for every selected Template and Fit process. |
| `model.rate_param(name, processes, channels)` | A free normalization shared across channels, e.g. constrained by a control region. |
| `model.param(name, mean, sigma)` | Gaussian constraint on a parameter of your own PDF. |
| `model.unconstrained(name)` | A flat prior for a nuisance (`shapeU`, or `flatParam` inside workspaces): the data determine it, and its up/down variations only set the scale of the parameter. |
| `model.mc_stats(enabled=True)` | MC statistics, on by default: one log-normal per process (the MC uncertainty of its yield). `auto=True` uses `autoMCStats` in binned channels instead; it is off because it stalls fits in some Combine builds. |
| `group=` on `lnN`/`shape_shift`, `model.group(name, [...])` | Nuisance groups, for `--freezeNuisanceGroups`. |

- A nuisance name used in several processes or channels is one correlated parameter. This holds across templates,
  fitted PDFs, and workspaces: the workspace variables carry the nuisance's name.
- Fitted parameters become `p + theta * shift` through RooFit's `RooCustomizer`, so the workspace holds ordinary RooFit
  objects (`<param>_eff` formulas).
- Selections (`processes=`, `channels=`) take a name, a glob, or a list. A `!pattern` entry excludes.
- A name cannot be both `lnN` and a shape uncertainty: Combine forbids it.

## Signals and POIs

`signal=True` scales a process by the default POI (`r`, range `poi_range`). For several POIs, call
`model.add_poi("r_x", range=(lo, hi))` and pass `poi="r_x"` to the signal. `commands.sh` maps every signal to its POI with
`multiSignalModel` and selects one POI per command (`--redefineSignalPOIs`, the others fixed to zero). Normalize signal
samples to a reference rate (e.g. 1e-15); the limit on `r` is then in units of that reference.

## Output

| File | Content |
|---|---|
| `combined.txt`, `<channel>.txt` | Datacards. Paths are relative to the card, so the directory can be moved. |
| `shapes/<channel>.root` | TH1 shapes, or the workspace `w`. |
| `model.json` | Yields, MC uncertainties, nuisances per process, fit results, and envelope choices. |
| `commands.sh` | text2workspace and common Combine commands for this model. |
| `figures/` (`plots=True`) | Expected stack per channel, each MC fit over its histogram, and the functions of each envelope over the data (`<channel>_<process>_envelope`). |

After `combine -M FitDiagnostics ... --saveShapes --saveWithUncertainties`, run
`python3 -m mu2ecombine.plots fitDiagnostics.<name>.root` in the output directory for pre-fit and post-fit figures with
data/prediction ratios (in `figures/postfit`, with `postfit_yields.json`).

To scan a parameter (e.g. a signal mass), loop in Python and write one model per point.

To scan the observable range without refitting, narrow a written model:

```python
mc.narrow_model("output/search", "output/search_102_105", {"sr": (102., 105.)})
```

Templates keep the bins inside the range. PDFs (fits, your own PDFs, and an envelope with all its functions) are
renormalized over the range, with their yields scaled to the fraction inside it. Only the range changes, and nothing
is refit. Rate and MC statistical uncertainties stay as evaluated over the full range.

## Cut-and-count models

`mc.counting_model(model)` derives a cut-and-count model from a shape model: one bin per channel, in the window that
maximizes S/sqrt(S+B) of the expected yields (a channel without a signal process uses its full range), or in a window you
give. It returns `(cc, windows)`; `cc.write("output/search_cc", shapes=False)` writes the counting cards.

```python
cc, windows = mc.counting_model(model, windows={"sr": "optimize", "cr": "full"}, inputs={"sr": {"bkg": bkg_th1}})
cc.write("output/search_cc", shapes=False)            # windows = {"sr": (lo, hi), "cr": (lo, hi)}
mc.window(signal_th1, background_th1)                 # (lo, hi): the S/sqrt(S+B) window of two TH1s
mc.window_kappas(results["sr"], "dio", 102., 105.)    # {nuisance: (k_up, k_down)} of one process in a window
```

The yields are the shape model's in the window; the MC uncertainty of a process is the relative error of its `inputs` histogram
in the window (default: the relative error the model reports for the whole channel). Each shape uncertainty (template
variations, `shape_shift`s, parameters of a fitted PDF at theta = +-1) becomes a log-normal rate factor from the up/down
yields in the window (constrained, also if the shape model gave it a flat prior); an `Envelope` becomes `envN_<channel>`,
1 + the relative uncertainty of its sideband fit extrapolated into the window (from the fit's covariance matrix). The model-level
terms (`lnN`s, rate parameters, groups, mc_stats, POIs, header) are copied; edit `cc` afterwards to change them (e.g. drop a
floating rate parameter that a one-bin channel cannot constrain). 2D channels are refused.

## Developing a process shape

`model.fit_process(channel, process, figdir="debug")` builds one process alone: it fits a `Fit` (and refits its
variations), builds a `Template`, or fits an `Envelope` after the channel's other processes. It prints the result, draws
the fit to `figdir` (for a `Product` in a 2D channel, the fit of each component and the 2D template), and returns the built channel without writing a model. Use it to iterate on one component's
function, starting values, or fit range.

## Examples

- [examples/toy_model.py](examples/toy_model.py): synthetic, self-contained. It covers every process kind, a control
  region with a `rateParam`, hand-built RooFit PDFs (one with a nuisance inside), and two POIs.
- [examples/toy_model_2d.py](examples/toy_model_2d.py): a 2D (p, t) channel with `Product` and TH2 processes and
  shape shifts along each axis.
- `python3 -m unittest discover -s tests` runs the tests. The text2workspace test is skipped when Combine is not set up.

## Layout

| Module | Contents |
|---|---|
| `hist.py` | TH1 and TH2 helpers (`rebin_to`, `total`, `transformed`, `convolved`, `replace_tail`, `unroll`, `roll`, ...) |
| `inputs.py` | `Mu2eEvtAnaFile` and `Sample`: histograms and systematic variations from Mu2eEvtAna files |
| `physics.py` | `mu2e_physics`: constants read from `plotter/physics/Mu2ePhysics.C` |
| `shapes.py` | Process shapes: `Template`, `Fit`, `Pdf`, `Product` |
| `pdfs.py` | Predefined RooFit PDFs, fitting, and nuisance parameters on fitted PDFs |
| `envelope.py` | Data-driven `Envelope` backgrounds (`RooMultiPdf`) |
| `model.py` | `Model`, channels, uncertainties, and `commands.sh` |
| `datacard.py` | Datacard and shape file writing |
| `plots.py` | Expected stacks, fit QA, and post-fit figures from FitDiagnostics |
| `combine.py` | Loading the Combine library and reading limit outputs |
| `narrow.py` | `narrow_model`: a written model restricted to narrower observable ranges |
| `counting.py` | `counting_model`, `window`, `window_kappas`: the cut-and-count model of a shape model |

## Limitations

- Tested with Combine v10.1.0 and ROOT 6.32.
- `autoMCStats` (`model.mc_stats(auto=True)`) is off by default, because it stalls AsymptoticLimits in some Combine
  builds. The default MC statistics term is one log-normal per process on its yield, which ignores bin-to-bin MC
  fluctuations in the shape.
- The AsymptoticLimits results were validated against earlier, independent implementations of the same analyses. The
  toy-based `HybridNew` command in `commands.sh` has not been checked yet.
- Not yet supported: unfolding (truth-bin signals with regularization), and the 2D limitations listed in [2D observables](#2d-observables).
