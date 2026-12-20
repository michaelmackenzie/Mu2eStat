# Design history of mu2ecombine

*Moved from Mu2eEvtAna/combine/PLAN.md (design notes written in the Mu2eEvtAna clone). Paths below refer to the original author's test areas; the code now lives in Mu2eStat.*

# mu2ecombine: plan and status

The working document for `Mu2eEvtAna/combine`. Read it first when continuing the work. The user documentation is
[README.md](README.md).

## Directives (2026-10-11/12)

- **Combine does the statistics.** The package builds model inputs: cards, shapes, and workspaces. Its only fitting is
  for building inputs (MC shape fits, envelope candidates), done with RooFit.
- **Users run Combine directly.** The output directory is a plain, relocatable Combine model. `commands.sh` lists
  common commands, and there is no black-box "run" stage.
- **Python, not YAML.** Models are short Python scripts. Dataset definitions are Python modules the user imports.
- **Easy, not rigid.** A new model, e.g. a new BNV signal, should take a few lines.
- **ROOT and RooFit objects, not package classes (2026-10-14).** Histograms are TH1s, observables are RooRealVars, and
  PDFs are RooAbsPdfs, in and out. Package-specific classes are kept to the strategy objects (`Template`, `Fit`, `Pdf`,
  `Envelope`), the `Model`, and the Mu2eEvtAna file/sample readers. numpy is only an internal detail.

## Design

- `hist.py`: functions on TH1s that return detached TH1Ds: `rebin_to` (strict edges), `total`, `transformed`,
  `convolved`, and `replace_tail`. Inputs are copied on intake, so file ownership never matters.
- `inputs.py`: `Mu2eEvtAnaFile` (`hist`, `variation(name, set)` from `inc/Systematics.hh`, Norm tree) and `Sample`
  (weight x expected/seen completeness), both returning TH1Ds. Other files are read with ROOT directly.
- `physics.py`: `mu2e_physics` proxy to `plotter/physics/Mu2ePhysics.C`.
- `shapes.py`: `Template`, `Fit` (a predefined name or any RooAbsPdf), and `Pdf`. Variations are `(up, down[, mode])`
  tuples (modes shape / shape_only / rate); parameter nuisances are `{nuisance: {param: shift or "x%"}}`.
  `envelope.py`: `Envelope` (the validated families and chi2/F-test selection).
- `pdfs.py`: predefined functions built as plain RooFit PDFs (`make_pdf`), `fit_pdf`, and `add_nuisances`, which uses
  `RooCustomizer` to replace each fitted parameter by p0 + sum_k theta_k * (theta_k > 0 ? up_k : down_k). Histogram
  variations of fitted processes thus become parameter shifts from refits. `bin_fractions` integrates the PDF over each
  bin with RooFit.
- PDF parameters named after a model nuisance (`model.param` or any other nuisance name) are held during `Fit` fits and
  float in Combine: nuisances already inside a user's PDF.
- `model.py`: `Model`, `Channel`, `observable()` (a RooRealVar with its binning), and the writer. Channel modes:
  - binned (all templates): TH1 shapes. MC statistics are one lnN per process; `autoMCStats` is opt-in (`mc_stats(auto=True)`), off since 2026-10-12.
  - workspace (any PDF): a `RooWorkspace` holding templates as `RooDataHist` on the channel observable. Combine maps
    TH1s to `CMS_th1x`, which a `RooAbsPdf` in the same channel would not share.
- Nuisance bookkeeping per card:
  - Template variations are `shape` lines, including rate-only variations, which become scaled nominal templates.
  - Fitted and `Pdf` processes carry their dependence inside the workspace: parameter formulas plus a `<pdf>_norm`
    asymmetric-exponential rate term. The variables link to Combine's nuisance by name.
  - A nuisance that appears only in workspaces gets `param 0 1`. If any template uses it, its `shape` line declares it.
    Combine forbids `lnN` + `shape` with one name, and the writer refuses it too.
- `plots.py`: expected stacks (cumulative TH1s, no THStack) and fit QA plots.

## Status (2026-10-14)

The package was rewritten from the YAML version. The old tree and configs are kept outside the package at
`<test area>/mu2ecombine_tests/old_yaml_package_20261012/`.

| Item | Status |
|---|---|
| hist, inputs, physics, shapes, pdfs, envelope, model, datacard, plots, combine helpers | done |
| ROOT/RooFit refactor (TH1, RooRealVar, RooAbsPdf in the API; `Hist`, `Observable`, `Formula`, `ParamNuisance`, `Variation`, `RootFile`, `BuiltPdf` removed) | done 2026-10-14 |
| Post-fit figures from FitDiagnostics (`python3 -m mu2ecombine.plots`) | done 2026-10-14 |
| `commands.sh` with several POIs: every command selects one POI (no `--expectSignal`) | done 2026-10-14 |
| `workspace=True` (Model/channel): template channels written as workspaces on the channel observable, so template models generate toys for PDF models | done 2026-10-18 |
| `narrow_model` (range scans without refits, envelope kept) and `Model.fit_process` (one process alone, for development) | done 2026-10-18 |
| unittest suite (`tests/`, 19 tests, includes text2workspace and a GenerateOnly template -> PDF observable check) | passing |
| `examples/toy_model.py` (all process kinds, CR + rateParam, user Pdf + param, 2 POIs) | runs; t2w + AsymptoticLimits OK |
| Analysis scripts (outside the package) | `main/mumep_ana/analysis/mu2ecombine/{run1a_samples,mumep,mumem}.py`, `main/BNVAna/combine/bnv_run1a.py` |

### Validation (outputs in `<test area>/mu2ecombine_tests/v2/`)

- **mu- -> e+, set 40, templates:** all 9 yields equal the previous validated values. Expected AsymptoticLimits at
  90% CL are identical at every quantile (median 147.19). The 147.19 in the old log is a 90% CL number; at the 95%
  default it is 176.9.
- **mu- -> e+ envelope** on the reference pseudo-data (`refenv_data.root`), 90% CL: every family chi2 equals the
  old/macro values. Observed 102.97 (old macro 103.15). Two "expected" medians, not to be confused:
  - a posteriori (bands from the observed-data run, Asimov from the b-only fit to data): 173.75;
  - a priori (`-t -1`, the pre-fit Asimov): 175.0.
- **ROOT/RooFit refactor (2026-10-14, outputs in `mu2ecombine_tests/v3/`):**
  - All limit quantiles are identical to v2 for mumep, mumem, the envelope (both definitions above), and BNV m900.
  - Yields are identical.
  - Envelope chi2 values differ from v2 by at most 0.008. The only cause is `bin_fractions`, which now uses RooFit
    integrals over each bin instead of 8 midpoint samples per bin. With the old sampling swapped back in, the new code
    reproduces every v2 chi2 exactly.
  - Against a 4000-point reference, the RooFit integrals agree to ~1e-11, while 8-point sampling is off by up to 1e-5
    per bin (Chebychev order 4).
- **mu- -> e-, set 20:** binned fits (Chebychev, uniform, a RooGenericPdf), shape from sets 20 + 1020, and the DIO tail
  convolution via `replace_tail`. All 7 yields are equal, and expected limits are identical (median 11.25,
  +1 sigma 17.77).
- **Nuisance linking:** in the combined workspace, the fitted signal mean moves by the refit shift with the same
  `Scale` variable that morphs the binned templates.

## Open issues

1. **autoMCStats in the local Combine build** (`main/combine`, v10.1.0 + ROOT 6.32 from rootana) makes AsymptoticLimits
   stall (>90 s, then "Will search for NLL crossing by stepping") and MultiDimFit fail. This happens even for a
   trivial synthetic card. The same cards without autoMCStats run in about 3 s. It is not specific to BNV inputs, empty
   bins, or `pscale`. The likelihood evaluated directly in PyROOT has its minimum at the nominal point. Suspect the
   build (CMSHistErrorPropagator/minimizer). Rebuild Combine against the ROOT in use, or test another Combine
   installation. autoMCStats is therefore off by default (per-process lnN instead); `mc_stats(auto=True)` turns it back on. The BNV m900 limit without
   autoMCStats: median r < 120 (95% CL).
2. BNV (`BNVAna/combine/bnv_run1a.py`, outside the package): one model per signal family, for all 15 families of
   `analysis/datasets.C`.
   - N(gen) is read from `bnv_ngen.txt`, the long-lived decay fractions are applied, and the POI range is set per
     signal. Families without histograms are skipped.
   - Histograms exist now for `bnve3b0`, `bnvc2b0`, and `bnvl1b0` (median r < 120.7, 224.2, 1195 at 95% CL).
   - The default range is 105-201 MeV/c, which holds every e- line.
   - Momentum reach, checked 2026-10-14 with flat e- 100-260 MeV/c in MDC2025au (test outputs in
     `<test area>/bnvana_tests/high_momentum_reco/flat`):
     - The default reconstruction reaches 260 MeV/c with efficiency similar to 100-150 MeV/c.
     - Relaxing the CalPatRec/RobustHelixFit cuts adds only ~3%, so the default is kept.
   - The empty histograms above ~146 MeV/c come from the BNV ID: the OPA/TSDA veto removes the cosmic rays there.
   - The BNV ID cos(theta) 0.50-0.85 box capped the signal acceptance at high momentum: it kept 46% (175-200 MeV/c)
     and 6% (200-225) of reconstructed electrons. It was removed from the BNV ID on 2026-10-14 (+1% signal and cosmic
     tracks at 105-150 MeV/c). The background histograms in `BNVAna/histograms` still use the old ID until they are
     remade.
3. Not yet covered: unfolding (truth-bin signals with `multiSignalModel` + `constr` regularization), 2D observables,
   and a HybridNew recipe check.

## 2D observables, e.g. (p, t) fits (started 2026-11-02)

Work on branch `mu2ecombine-2d` of the **mumep clone** (`<a Mu2eEvtAna clone>`), from main
7072d7b. Baseline: 21 tests pass with Combine set up (`env_standalone_mu2e.sh` in
`main/combine/HiggsAnalysis/CombinedLimit`; without Combine the two narrow tests error).

### Design (phase 1: binned, unrolled)

- **Channel on two observables:** `model.channel("sr", (p, t))`, a tuple of two RooRealVars, each with its binning.
  1D channels are unchanged. `Channel.axes = (p, t)`, `Channel.axis_edges = (ex, ey)`; `Channel.edges` is the
  *unrolled* binning 0..nx*ny (bin index), so the existing 1D build/write code path runs on unrolled TH1Ds.
  Unrolling convention: global bin `k = iy * nx + ix` (x fastest), stated in the README and in `model.json`.
  `Channel.obs` for a 2D channel is a bin-index RooRealVar `<ch>_bin` (0..N, N bins), used only in workspace mode.
- **Inputs:** a TH2 (or list of TH2s) is rebinned strictly to (ex, ey) (`hist.rebin2_to`) and unrolled
  (`hist.unroll`); a Template of TH2s works as in 1D (shape=, variations=). Data may be a TH2.
- **`Product(x_shape, y_shape, rate=None)`** (new, shapes.py): a factorized 2D shape from separate 1D shapes, each a
  TH1/list (template), `Template`, or `Fit` on that axis's RooRealVar (fit in 1D on that axis's binning). The 2D
  template is rate * outer(fx, fy), fx/fy the normalized bin fractions, unrolled. `rate` is a number, a TH1/TH2 (its
  integral in range), or by default the x component's rate. MC rel error from the rate source (x component).
  Variations: each component's own variations (Template.varied, Fit refits, Fit nuisances=) give varied 1D fractions;
  the 2D up/down is the outer product with the other axis nominal (or varied, if both axes carry the same nuisance).
  Mode "shape" keeps the rate change of the component carrying it; "shape_only" normalizes; "rate" is rate only.
- **`shape_shift(..., axis=None)`:** `axis` is an observable name. In a 2D channel, a shift applies along `axis`
  (Template TH2: per-slice `transformed` along that axis; Product: the component on that axis). A shift without
  `axis` in a 2D channel is an error. In 1D channels, `axis` (if given) must match the channel observable name or the
  shift is skipped there, so one `pscale` with axis="p" covers 1D p channels and 2D (p, t) channels.
- **Not in phase 1 (clear ModelError):** top-level Fit / Pdf / Envelope in a 2D channel, `narrow_model` of a 2D
  channel, blind windows in 2D (accept `blind={"p": (lo, hi)}` for plots only, or refuse).
- **Plots:** 2D channels get prefit stacks of the x and y projections (`<ch>_prefit_<axis>`), each Product component's
  1D fit QA (existing plot_fit on the component), and a 2D template figure per process (COLZ). Post-fit plots
  (FitDiagnostics) roll the unrolled shapes back and draw projections.

### Phase 2 (later)

- Workspace 2D: `Product` of Fits as a `RooProdPdf` on (p, t) with the RooCustomizer nuisances, RooDataHist2D data
  and templates; Combine supports multi-observable workspace PDFs. Needed for unbinned/continuous 2D fits and 2D
  toys. Envelope on one axis times a fixed other-axis shape.
- Conditional shapes (y shape depending on x slices) if the factorized approximation fails for a process.

### Status

| Step | Status |
|---|---|
| hist.py 2D helpers (is_th2, arrays2, make2, rebin2_to, unroll, roll, transformed2) | done (2026-11-02) |
| Channel on (x, y), TH2 templates/data, shape_shift axis= | done (2026-11-02); narrow_model refuses 2D |
| Product shape (templates and Fits per axis, variations, shifts) | done (2026-11-02); Fit components in `ChannelResult.components[proc][axis_name]` (not `fits`), summary `components` |
| Plots (projections, 2D templates, postfit projections), model.json axes | done (2026-11-02): `plot_model_2d` (`<ch>_prefit_<axis>`, `<ch>_<proc>_<axis>_fit`, `<ch>_<proc>_2d`), `plot_fit(obs=, edges=)`, `fit_process` for Products, `project_postfit` (quadrature errors) |
| Tests (2D template, Product of Fits, shift along each axis, t2w + AsymptoticLimits), README, example | done (2026-11-02): 34 tests; README "2D observables"; examples/toy_model_2d.py (expected limit r < 4.72 on the Asimov data, FitDiagnostics + postfit figures checked) |
