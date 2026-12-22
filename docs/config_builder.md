# Config-driven model builder

`mu2estat.config_builder` builds a Combine model from a JSON file, so an ordinary analysis needs no hand-written builder.
Selections and cuts stay in the Mu2eEvtAna JSON; the builder only reads histograms and `Norm` trees from the Mu2eEvtAna
files and applies the normalizations you state. **Every number comes from the config or an override: there are no default
physics values**, and a missing N(generated) or livetime is an error (nothing is estimated).

```bash
python -m mu2estat.config_builder --validate cfg.json scale.cosmics=1.2       # schema + overrides, no ROOT files needed
python -m mu2estat build --builder mu2estat.config_builder --out out/model \
    --param config=cfg.json --param hist_dir=/path/to/hists --param scale.cosmics=1.2
python -m mu2estat run limits --builder mu2estat.config_builder --out out/lim \
    --build-param config=cfg.json --build-param enable.rpc=1
```

The same `config=...` and override parameters work through the MCP server and the Mu2eBO (`statkit`) builder path.
`examples/config_builder_example.json` is a complete signal-region + control-region example (its numbers are placeholders).
In Python: `config_builder.make_model(cfg, **overrides)` returns `(Model, info)`; `build(outdir, config=..., **overrides)`
writes the model plus `config_builder.json` (expected window yields per channel and process, per-file weights, overrides).

## Schema (`"schema": "mu2estat.config_builder/2"`)

Unknown keys are errors that name the key path (`channels[sr].observable.lowedge: unknown key`); all problems are listed.
`/2` is `/1` plus the keys marked **/2** below; a `/1` config is still accepted and builds as before, and using a `/2` key in
it is an error (`requires schema 'mu2estat.config_builder/2'`). The one change to a `/1` card is the line
`nuisance edit freeze yieldScale` (the automatic `yieldScale` is now frozen in the card; every task froze it already).

| key | meaning |
| --- | --- |
| `name` | model name |
| `inputs_param`, `allow_unused_inputs` | optional: name of the builder parameter that carries the step's input files (default `hist_files`); `true` to accept input files no sample uses |
| `hist_dir` | optional directory prepended to relative file names (override `hist_dir`); absolute paths and URLs are used as is |
| `poi` | `{"range": [lo, hi], "reference": {"value": x, "label": "..."}}`; `reference` (e.g. the BR at r=1) is recorded in `config_builder.json` and, in `/2`, written to the card header (see "Card header") |
| `empty_process` | **/2** `"drop"` (default) or `"error"`: what to do with a process that is empty after the cuts, see "Empty processes" |
| `workspace` | **/2** `true`: write template-only channels as RooWorkspaces too (`Model(workspace=True)`), so any model of the same channels can generate data for another (default false) |
| `figure_label` | **/2** `[left, right]`: the header of the model figures (strings or `null`); default: the model name and `poi.reference.label` |
| `card_comments` | **/2** list of one-line strings written as `# ...` lines in the card header (see "Card header") |
| `groups` | **/2** `{group name: pattern or list of patterns}` over nuisance names (lnN, shape_shift, variation and param names, and `mcstat_<channel>_<process>`); a pattern that matches nothing is an error. Written as `<group> group = ...` for the members that are in the card |
| `scale_params` | **/2** `{"processes": "*" (patterns, default `*`), "init": 1, "range": [0, 100], "frozen": true}`: one rate parameter `scale_<process>` per process of the model (sorted by name, only that process), for assumption scans (`--setParameters scale_dio=0.5`). A `rate_params` entry of the same name is an error |
| `counting` | **/2** the cut-and-count model written next to the shape model: `{"window", "dir", "drop_rate_params", "lnN", "enabled"}`, see "Counting model" |
| `samples[]` | `name`, `files` (list, summed) or `input` (pattern on the step's input files, see below), `signal` (default false), `enabled` (default true), `scale` (default 1), `title`, `color` (**/2**: a ROOT colour index or `"#rrggbb"`, for the figures), `files_mode`, `normalization`; `data` (**/2**: `true` marks a data ensemble, not a process; see "Envelope and data") |
| `channels[]` | `name`, `hist` (path inside `Ana/Hist`, e.g. `trk_40/obs`), `observable` `{name, lo, hi, bin_width, title}`, `processes`, `fixed_window`, `title`, `blind` (**/2**: `[lo, hi]`, the window excluded from envelope fits and marked on figures; it does **not** blind Combine: use the `limits` task's `data=blind` for that); `data` and `envelope` (**/2**, see "Envelope and data") |
| `channels[].processes[]` | `sample`, `name` (default: the sample name), `hist` (overrides the channel's), `variations` |
| `rate_params[]` | `name`, `processes`, `channels` (default `*`), `init`, `range`, `frozen` (**/2**: also write `nuisance edit freeze <name>` as the last card lines): a free factor shared by the matching processes of several channels (a control-region constraint). The builder also adds `yieldScale` (all processes and channels, init 1, range 0-100) unless a rate_param of that name is declared (yours is kept): it is frozen in the card and by every task at 1, and `livetime_scan` scans it. Recorded in `config_builder.json` as `auto_rate_params` |
| `uncertainties.lnN[]` | `name`, `kappa` or `up`+`down`, `processes`, `channels`, `group` (**/2**: the nuisance group the lnN belongs to) |
| `uncertainties.params[]` | **/2** `name`, `sigma`, `mean` (default 0): a Gaussian constraint on a parameter of a fitted PDF (`Model.param`; written only if a PDF of the model has that parameter) |
| `uncertainties.shape_shift[]` | `name`, `shift`, `stretch`, `about`, `processes`, `channels`, `axis` (as `Model.shape_shift`) |
| `uncertainties.unconstrained` | list of nuisance names given a flat prior |
| `uncertainties.mc_stats` | `true`/`false` or `{enabled, auto, threshold, min_rel}`; absent = the `Model` default (log-normal per process, autoMCStats off) |

**Normalization** (`samples[].normalization`):

- `{"method": "ngen", "npot": N, "rate": r}`: weight = `npot * rate / N(gen)`, N(gen) from the Norm tree (`ngen_ok` must be 1).
- `{"method": "livetime", "exposure": seconds}`: weight = `exposure / simulated cosmic livetime` (`live_ok` must be 1).
- `{"method": "expected", "events": N}`: the full dataset's expected events; histograms scale by `N / events seen`. Use it only
  when you state the number explicitly (one file).
- **/2** `{"method": "weight", "weight": w}`: every event has the weight `w` (nothing is read from the Norm tree).

**/2, explicit numbers for Norm trees without counts** (files made before the subrun counts existed have `ngen_ok = live_ok = 0`;
nothing is estimated, so the config states the numbers):

- `ngen` (method `ngen`): N(generated) of the dataset, replacing the Norm tree's. `generated_livetime` (method `livetime`): the
  generated cosmic livetime in seconds.
- `events` (methods `ngen`, `livetime`, `weight`): events in the full dataset. The histograms are multiplied by the completeness
  `events / events seen` (the Norm tree's `nseen`, summed over the files), as `expected` does. For `ngen`/`livetime` it needs the
  explicit `ngen`/`generated_livetime` (with the tree's own count the builder already corrects for events not processed).
- `spectrum_width` (method `ngen`): a factor multiplying the weight, e.g. `E_max - E_min` of a sample generated flat in energy
  and weighted by a spectrum density.
- Precedence rule: **a stated count is never silently overridden by the Norm tree, nor the tree by the config.** If the tree has
  a usable count (`ngen_ok` / `live_ok`) for every file, its sum must agree with the stated number to 1e-6 relative, otherwise the
  build fails naming both numbers; if the tree has none, the stated number is used. The stated number is the total of all the
  sample's files (`files_mode` must be `pooled`, or there is one file); overrides (`ngen.<s>` ...) are held to the same rule.
- Weight = `npot * npot_scale * rate * spectrum_width / ngen * completeness` (times the sample's `scale`, and `signal_scale` for
  signals); `livetime`: `exposure / generated_livetime * completeness`; `weight`: `weight * completeness`. The numbers used and
  their source (`config` / `norm tree`) are recorded per sample in `config_builder.json` (`samples.<s>.normalization`).

`files_mode`: `pooled` (default for `ngen`: the files are chunks of one dataset, N(gen) is summed) or `parts` (default
for `livetime`: each file is its own part, e.g. the target/outside split cosmics, each normalized to the exposure with its own
livetime). The sample's `scale` (and `signal_scale`/`livetime_scale`) multiplies the weight afterwards.

**Variations** (`processes[].variations[]`) become shape nuisances of that process: `{"name": n, "systematic": "Scale",
"set": 40}` reads the Mu2eEvtAna `sys_<set>` histograms by systematic name, or `{"name": n, "up": "sys_40/obs_1",
"down": "sys_40/obs_2"}` names the histograms (relative to `Ana/Hist`). Both are normalized like the nominal histogram.
`mode` (default `shape`) is `shape` (shape and rate change), `shape_only` (the variations are normalized to the nominal rate) or
`rate` (only the integral changes, an asymmetric log-normal); any other value is a validation error.

**Observables**: channels with different range or binning need different observable names (`p_sr`, `p_cr`); the
validator checks this. The histogram in the file may be finer and wider than the window; its bin width must divide the
window.

## Shapes and rates per process (schema /2)

By default a process is a template of the channel histogram: the bin contents are the rate and the shape. Two optional
keys of a process change that, using only mechanisms of `mu2ecombine` (`Template(shape=...)`, `Fit`, `Uniform`):

```json
{"sample": "cosmics",
 "shape": {"model": "fit", "function": "chebychev", "order": 1, "binned": true,
           "hists": ["trk_9175/obs"], "fit_range": [95, 110], "fit_range_note": "default",
           "sparse_fallback": {"min_filled_fraction": 0.75, "model": "uniform"}},
 "rate": {"from": ["trk_9175/obs"], "scale": 0.0013},
 "rate_fallback": {"hists": ["trk_1075/obs"], "divide_by": 754.0}}
```

**`shape`** (the shape source and treatment; the rate stays that of the process histogram unless `rate` says otherwise):

| key | meaning |
| --- | --- |
| `model` | `template` (default; the histogram is the shape), `fit` (a fitted `function`), `uniform` |
| `hists` | histograms (paths relative to `Ana/Hist`, like `hist`) the shape is taken from, instead of the process histogram; each is rebinned and cut to the window (template) or to the fit range (fit); it is an error if its bins do not nest in the window |
| `combine`, `weights` | required with more than one histogram: `sum` (raw sum, only if stated), `unit` (each histogram is normalized to unit area before the sum) or `weights` (the listed `weights`, one per histogram, applied before the sum) |
| `function`, `order`, `params` | (`fit`) one of `gauss`, `cb`, `dscb`, `landau_cb`, `exponential`, `power`, `chebychev`, `bernstein`, `exp_poly`, `endpoint`; `order` for the polynomial-like functions; `params` `{name: [init, lo, hi]}` or `{name: value}` to replace the start values and ranges |
| `binned` | binned (default) or unbinned fit |
| `fit_range` | `[lo, hi]` fit range; it may extend beyond the channel window (not for `chebychev`/`bernstein`), and then the shape histograms must have entries there: **the build fails, it never silently falls back to the window**. `fit_range_note` (e.g. `"default"`) is appended to the card's `# Shape fit range` line |
| `sparse_fallback` | `{min_filled_fraction, model}`: if fewer of the window bins of the process histogram have entries, `model` (`uniform`) replaces the fit |

Variations of a process work with every shape model: a template gets them as `Template` variations, a binned fit refits the
shifted histograms, an unbinned fit shifts the parameters. A variation may list several sets (`"sets": [...]`, exactly one of
`set` / `sets`); the histograms of the sets are summed. `prior.<nuisance>=off|constrained|free` switches a nuisance off, or makes
it a constrained or a free parameter.

### Control regions

A low-rate process in the signal region with a high-rate control region can take what it needs from the control region:

1. **Shape from a control region, rate from the SR**: `shape.hists` = the control-region histogram(s), for `template` and
   `fit` alike. The rate is the process histogram's window integral and its MC uncertainty is the SR's.
2. **Shape from SR and CR together**: `shape.hists` = `[SR, CR, ...]` with `combine` `unit` (each normalized to unit area, so
   the high-rate region does not simply outweigh the other), `weights` or `sum`. *Combining assumes that the histograms have
   the same shape* (the control region only differs by selection or statistics); check it before you rely on it.
3. **Rate from a control region scaled to the SR**: `rate: {"from": [paths], "window": [lo, hi], "scale": x}` sets the rate to
   `x` times the integral of the `from` histograms over `window` (default: the channel window); the bins follow the
   control region. Instead of `scale`, `"scale_from": {"numerator": h_SR, "denominator": h_CR, "window": [lo, hi], "lnN":
   name}` measures the transfer factor `x` as the ratio of two (looser, higher-statistics) histograms. The MC uncertainty of
   the process is then that of the *control-region* histograms (the SR's single event no longer counts), and the factor's
   relative uncertainty is added in quadrature, or becomes the log-normal `name` if `lnN` is given. The measured factor,
   its uncertainty and both integrals are recorded in `config_builder.json`. `rate` and `rate_fallback` are mutually exclusive.

**`rate_fallback`** `{"hists": [...], "divide_by": x}`: only if the process histogram has no events in the window, the rate is
the summed integral of `hists` divided by `x` (the cosmic CRV-tagged/vetoed ratio of the Run 1A analysis); a template is then
built as a `uniform` shape with that rate. With events in the window nothing changes.

**`tail`** `{"start": 102, "truth": "trk_10/MC_GenE", "response": "trk_10/dP", "rel_error": 0.2}` (build_model.py's DIO tail): the
process histogram's bins above `start` are replaced by the `truth` spectrum convolved with the `response` (x_reco - x_true),
normalized to the process histogram's content above `start` (so the window yield is unchanged); the replaced bins get an MC
uncertainty of `rel_error` x content, and the bins below `start` are untouched. All four keys are required. Only the process
histogram (rate histogram, and the shape if `shape.hists` is not given) carries the tail; histograms listed in `shape.hists`
are used as they are. Not applied if the channel window ends at or below `start` (recorded as `applied: false`). A fit range
beyond the window is an error with a tail (the replacement covers the window only), and `tail` cannot be combined with `rate`.
Override `tail.<channel>.<process>=0` uses the process histogram unchanged, `=1` requires the block (also `tail.<process>`).
The treatment records `tail: {start, truth, response, rel_error, applied}`.

Overrides: `shape.<channel>.<process>` (model), `function.`, `order.`, `fit_range_lo.`, `fit_range_hi.`, `shape_hists.`
(comma-separated paths), `shape_combine.` (`sum`/`unit`), `params.` (`name=init,lo,hi;name=value`), `binned.`,
`rate_from.<channel>.<process>=0/1` (switch the `rate` block off/on), `rate_scale.` (the explicit `scale`) and `tail.<channel>.<process>=0/1`; each also in a
`<head>.<process>` form for all channels, `binned` and `prior.<nuisance>` globally. All are checked without ROOT files
(function and parameter names, ranges, combination rules) and listed by `describe-config`.

The treatment actually applied is recorded per channel and process in `config_builder.json` (`channels.<ch>.treatment`: model,
function, order, fit range, `sparse` fraction and whether the fallback was taken, `combine`, the control-region `rate` block,
and, after the build, the fit status and chi2/ndf read back from `model.json`); the fits are drawn in `<channel>_<process>_fit`
when figures are on.

### Control-region models (SR + control channels, CR-constrained rates)

A model with control regions is a plain list of channels: the signal region and each control region are channels with their
own histogram path, observable range and process list, and the processes share names (so rates and nuisances are common). The
region arithmetic of an analysis (which sets, which tracks, which backgrounds, which range) is not in the schema: an exporter
evaluates it once. `examples/run1a/mumem_75_cr4000.json` and `mumep_40_cr4000.json` are the charge-inverted (e+) RMC control
region of the mu- --> e- search and its mu- --> e+ counterpart, as `build_model.py -c 4000` builds them: no signal and no
blind window in the control channel, the DIO only in the channel that selects e-, a floating RMC rate (`rate_params`
`rmcNorm` on `rmc*`, no `rmcN`/`lumi` on the RMC) and an unconstrained RMC spectrum (`uncertainties.unconstrained`
`RMCPower`, `RMCEndpoint` for the `mumem` file). No counting block (a single bin cannot use the control region). The
priors are overrides of the same file: `prior.RMCPower=constrained prior.RMCEndpoint=constrained` is the "prior" model of the
analysis' RMC constraint study. To fit one region alone, mask the others (Combine channel masks): the `limits` and
`parameter_scan` tasks take `mask_channels=<channel,...>` (the workspace is made with `--channel-masks` and `mask_<channel>=1`
is set), e.g. `mask_channels=cr4000_75` for the signal region alone, or `mask_channels=set_75 freeze=r` to scan what the
control region alone measures. `examples/run1a/rmc_constraint.py` runs that study (limits SR / SR+CR / spectrum frozen, scans
of RMCPower, rmcNorm and RMCEndpoint in the control region) from the two files.

## Envelope and data (schema /2)

**`envelope`** (channel) adds a data-driven background, `mu2ecombine.Envelope`: function families are fit to the data outside the
channel's `blind` window and packed into a `RooMultiPdf` that Combine profiles over (discrete profiling). The process is called
`env` (`name` changes it, `title` is "Background envelope"). All settings are written out; `families`, `absorbs`, `chisq_p_min` and
`ftest_p_max` are required:

```json
"envelope": {"families": {"chebychev": [1, 4], "exponential": [1, 3], "power": [1, 3], "exp_poly": [1, 4],
                          "endpoint": [0, 2], "gauss_poly": [0, 3], "gaussian": [1, 1]},
             "absorbs": "*", "chisq_p_min": 0.001, "ftest_p_max": 0.2,
             "enforce_ftest": true, "keep_all": false, "penalty": 0.5, "starts": 4}
```

`families` is `{family: [min_order, max_order]}` (the block above is `mu2ecombine.DEFAULT_FAMILIES`; every family is listed in
`mu2ecombine.ALL_FAMILIES`); `absorbs` the processes (patterns) the envelope replaces in the card, which stay in the model as
fixed backgrounds of the sideband fits (`"*"`: every non-signal process); an order is accepted if p(chi2) > `chisq_p_min` (on
Asimov data p(chi2 + ndof)), a family stops growing when the next order does not improve it with p(F) < `ftest_p_max`. Optional:
`enforce_ftest`, `force_orders` (`{family: order}`), `keep_all`, `penalty` (RooMultiPdf NLL correction per parameter), `starts`
(fit starting points), `name`, `title`. The process list still names the backgrounds (their shapes and rates are the fixed
background of the fits and the Asimov data); `lnN` selections may name the envelope process (`"!env"`: the luminosity
uncertainty does not apply to a data-driven background; the card never carries an lnN on the envelope) and `scale_params`
and `mcstat_<channel>_env` include it. The yield scale of an envelope process is a free normalization, so a livetime scan
changes the signal only. Because Combine's observed limit uses the data in the card, run `data: observed` tasks only on
unblinded data: the blind window only keeps the window out of the envelope fits and marks it on the figures.
The written model's fit results (accepted families/orders with chi2, p-values and F-test) are returned in
`config_builder.json` under `channels.<ch>.envelope.written`; the full list of tested orders is in `model.json`.

**`data`** (channel) names the `data_obs` of the card, default `{"source": "asimov"}` (the expected backgrounds):

| source | keys | data |
| --- | --- | --- |
| `asimov` | | the expected backgrounds, including the absorbed processes |
| `toy` | `seed` | the expected backgrounds of the model without envelopes, Poisson-fluctuated bin by bin (`numpy.random.default_rng(seed)`, one generator per seed, channels in order); override `data=toy` uses seed 123456 |
| `sample` | `sample`, `hist` | histogram `hist` (default: the channel's `hist`) of a config sample weighted as its normalization says; flag the sample `"data": true` with `{"method": "weight", "weight": 1}` so it needs no channel |
| `file` | `file`, `hist` | histogram `hist` (default: the channel's) of a ROOT file: the path inside the file, or a Mu2eEvtAna histogram path under its `Hist` directory; `{channel}` is replaced in both |
| `model` | `model` | `data_obs` of the same channel of a model directory (the histogram of a binned channel, the data set of a workspace channel) |

A `sample` whose `"data": true` is not a process: it needs no channel (and is not reported as unused), it is read only by `data`
sources and honours `enable.<sample>` and `scale.<sample>`. The data are rebinned onto the channel binning (the bin edges
must align). Data sources are an explicit choice for the analysis: nothing is taken from the data unless the config or the
override names it.

## Overrides (flat scalars, for the CLI, MCP and Mu2eBO)

| override | effect |
| --- | --- |
| `scale.<sample>=x` | multiplies that sample only (`scale.cosmics=1.2`: +20% cosmics per unit live time) |
| `exposure.<sample>`, `npot.<sample>`, `rate.<sample>`, `expected.<sample>` | replace the config number (only for samples with that method) |
| `ngen.<sample>`, `generated_livetime.<sample>`, `events.<sample>`, `weight.<sample>`, `spectrum_width.<sample>` | **/2** the same for the explicit numbers (`ngen`/`spectrum_width`: method `ngen`; `generated_livetime`: `livetime`; `weight`: `weight`; `events`: `ngen`, `livetime` or `weight`). `ngen.<s>` also makes a sample explicit that the config did not state |
| `npot_scale` | **/2** multiplies the POT of every `ngen` sample (e.g. 1BB to 2BB exposure with the same inputs); not the `livetime`, `weight` or `expected` samples |
| `poi_lo`, `poi_hi` | the signal-strength range (replace `poi.range`) |
| `workspace=0/1` | write template channels as workspaces |
| `lnN.<name>=kappa` | replaces a symmetric or asymmetric lnN with this kappa |
| `enable.<sample>=0/1` | switch a sample (and its lnN/rate-param entries) off or on; a new background is added to the config with `"enabled": false` |
| `window_lo`, `window_hi`, `bin_width` | window of every channel except `"fixed_window": true` ones; `window_lo.<channel>` etc. always applies to that channel |
| `signal_scale` | multiplies the signal samples |
| `livetime_scale` | multiplies every livetime-normalized sample (not the `ngen` ones, signal included) |
| `shape.<ch>.<p>`, `function.`, `order.`, `fit_range_lo.`/`fit_range_hi.`, `shape_hists.`, `shape_combine.`, `params.`, `binned`, `rate_from.`, `rate_scale.`, `tail.`, `prior.<nuisance>` | **/2** the shape and rate treatments of a process; see "Shapes and rates per process" |
| `envelope=0/1`, `envelope.<channel>=0/1` | **/2** switch the channel's background envelope off (the channel is then built from the process shapes alone) or on (requires an `envelope` block; `envelope=1` needs one in at least one channel) |
| `data[.<channel>]=asimov` / `toy[:<seed>]` / `sample:<name>[:<hist>]` / `file:<path>[:<hist>]` | **/2** the data of the channel (or of every channel without its own `data.<channel>`), replacing its `data` block; see "Envelope and data" |
| `data_model=<dir>` | **/2** `data_obs` of every channel from the model directory `<dir>` (a model written by this tool or `build_model.py`); wins over `data` |
| `counting=0/1`, `counting_window[.<channel>]=optimize` / `full` / `lo,hi` | **/2** write the counting model (or not; `counting=1` without a `counting` block uses the defaults) and choose its window per channel; see "Counting model" |
| `hist_dir`, `mc_stats=0/1` | as in the config |
| `empty_process=drop/error` | overrides the config key of that name (see "Empty processes"); e.g. through the `overrides` string of `selection_test` and `optimize_selection` |
| `plots=0/1` | the model figures (default 1); see "Figures" |
| `hist_files` (or the name in `inputs_param`), `inputs_param`, `allow_unused_inputs=0/1` | the step's input files (comma-separated), their parameter name, and the unused-inputs switch; see below |

An unknown sample, channel, uncertainty name or override key is an error.

## Counting model (schema /2)

A top-level `counting` block (or the override `counting=1`) also writes the cut-and-count model derived from the shape model to
`<outdir>/<dir>` (default `cc`; a model directory like any other: `combined.txt`, `<channel>.txt`, `model.json`, `commands.sh`, no
`shapes/`; tasks take `model=<outdir>/cc`). It is `mu2ecombine.counting_model` (the port of `build_model.py`'s cut-and-count
model), built from the *same* fits as the shape model:

| key | meaning |
| --- | --- |
| `window` | `"optimize"` (default), `"full"`, `[lo, hi]`, or `{channel: one of those}`. `optimize` = the bins maximizing S/sqrt(S+B) of the shape model's expected yields in a channel that has a signal process; a channel without one (a control region) always uses its full range unless a window is given. `[lo, hi]` moves to the nearest bin edges |
| `dir` | output sub-directory (default `cc`) |
| `enabled` | `false` keeps the block but writes nothing (the override `counting=1` switches it on) |
| `drop_rate_params` | names of the rate parameters (`rate_params`, `yieldScale`, `scale_<process>`) left out of the counting model. A one-bin model cannot constrain a floating rate such as `rmcNorm` |
| `lnN` | lnN entries (same keys as `uncertainties.lnN`) that **replace** the entries of the same name in the counting model and add new ones: the stand-in for a dropped floating rate, e.g. `rmcN` |

What the counting model contains: one bin per channel; each process's yield is the shape model's expectation in the window, with
the relative MC error of its histogram in the window as its MC statistical lnN; the shape uncertainties (variations, `shape_shift`s,
fit parameters) become lnN rate factors (up/down yield ratios in the window; constrained also where the shape model gave the
nuisance a flat prior; a factor <= 0 is set to 0.001 with a warning); an envelope becomes `envN_<channel>`, 1 + the extrapolated
sideband fit's relative uncertainty in the window; data are the window integral of the channel's data. Copied unchanged: `lnN`s,
rate parameters (with their freezes), groups, the mc_stats setting, the POIs, the figure label and the card header, plus
`# Window (<channel>): lo - hi[ unit]` lines. `config_builder.json` has `counting` {dir, windows, channels: yields}.
`examples/run1a/*.json` carry `"counting": {"window": "optimize"}`, as `build_model.py` without `--no-cc` does
(`mumep_40_rmcfree.json` drops `rmcNorm` and restores `lumi` and `rmcN`, because `build_model.py --rmc-free` keeps the `rmcN`
prior in its counting model).

## Debugging a shape, comparing models

`python -m mu2estat fit-process cfg.json <channel> <process> --out DIR [--param key=value ...] [--reference MODEL_DIR]` (MCP
`fit_process(config, channel, process, overrides, reference, out_dir)`, Python `config_builder.fit_process`) builds one process
of one channel alone: it reads the histograms, fits a fitted shape (and refits its variations), builds a template or fits an
envelope, draws the figures (`<channel>_<process>_fit[_log].png`, `..._template`, `..._envelope`) and writes no card. The
overrides are the same flat keys as for the build (`function.<ch>.<p>`, `order.`, `fit_range_lo.`, `shape_hists.`, `hist_dir`,
...), so a shape choice can be tried before it goes into the config. The result's `metadata` holds `kind`, `rate`,
`mc_rel_error`, `treatment` (what the builder did: the entry of `config_builder.json`) and `fit` (function, fit_status, chi2,
ndf, params, at_limit, fit_range) or `envelope`; with `--reference` of a model built from the same config and overrides,
`reference` says whether the fit reproduces its `model.json` (same function/status/range, `max_param_rel_diff`, `chi2_rel_diff`).

`python -m mu2estat compare-models A B [--rel-tol 1e-6 --abs-tol 1e-12 --out DIR]` (MCP `compare_models(a, b)`; the task
`compare_models` with `other=B`, also through the Mu2eBO kit) compares two written models: the card lines (numbers to 1e-5, since
cards print 4-6 digits; a different line order and comment lines are reported separately), the rate and kind of every process,
the fits (function, status, range, chi2, parameters), every histogram of `shapes/<channel>.root` bin by bin, and the workspaces
(variable values, data sets, PDFs by name, class and value on a grid). Two numbers agree if `|b-a| <= abs_tol + rel_tol*max(|a|,|b|)`.
`metadata.identical` is 1 if nothing differs; the counts and the largest relative differences are flat metrics
(`n_rate_diffs`, `n_shape_diffs`, `max_shape_rel_diff`, `n_param_diffs`, `max_param_rel_diff`, ...) and `compare.json` lists
the differences. Counting models (`<out>/cc`) compare like any other model.

## Card header (schema /2)

For a `/2` config every card (`combined.txt` and `<channel>.txt`) starts with comment lines, in the format the analysis studies
read; nothing is written if none applies (a `/1` config never gets a header):

```text
# Combine model written by mu2estat.config_builder
# R_mue used for signal: 1.000e-15            <- poi.reference.value
# N(POT): 7.284e+18                           <- card_comments, verbatim, in order
# Signal efficiency (set_40): 1.066e-01       <- per channel with a signal normalized by `ngen`
# Combine model 'name' written by mu2ecombine; paths are relative to this file
```

`Signal efficiency` is the signal's card rate divided by `npot * rate` of its normalization (times `npot_scale`, `scale` and
`signal_scale`): with the reference branching fraction folded into `rate`, that is the number of signal events at r = 1, so the
line is the efficiency in the channel window. It is omitted for signals normalized any other way or with a `spectrum_width`;
with several signal processes in a channel the label is `<channel>/<process>`. A fitted process adds `# Shape fit range (<channel>/<process>): lo - hi MeV/c[ (note)]` after the R_mue/card_comments lines. `Model.header` in mu2ecombine takes a list of lines or a function of the built results.

## Figures and warnings

`build` writes figures to `<outdir>/figures` unless `plots=0`: mu2ecombine's per-channel pre-fit stacks, inputs and templates
(`<ch>_prefit[_log].png`, ...) and, from the config builder, `<ch>_overview.png` and `<ch>_overview_log.png`: every enabled
sample's normalized source histogram over its **full range** (not only the window; same histogram, weights and scales as the
model), backgrounds stacked, signals as lines, the fit window shaded, and MC statistical error bars on the stacked total (a
bin filled by one MC event shows as a huge error bar). A source histogram of more than 200 bins is merged for display to at most
100 (the y axis title gives the bin width). The header shows the model name and the `poi.reference.label`. The figure paths
are in `metadata.figures` and `files` of the build result (`mu2estat build`, MCP `build_model`; `run_task` with a builder adds
them as `metadata.model_figures`). A figure failure does not fail the build: it is `figure_warnings` in `config_builder.json`
and in the result metadata.

## Empty processes

After tight cuts (e.g. the candidates of `optimize_selection`) a background can have no MC entries left. `empty_process` (config
key, or the override `empty_process=...`; the override wins) says what to do; there is no silent default, every case is
reported:

* `drop` (default): the process is removed from that channel's model, a `WARNING` is printed, and `[{channel, process, reason}]`
  is recorded as `dropped_processes` in `config_builder.json` and in the metadata of the build, `selection_test`
  (also a warning line) and the `optimize_selection` checks (`candidates[].check.dropped_processes`). A process counts as empty if
  its yield in the channel window is zero or negative, or if it is fitted (`shape.model` `fit`) and its shape histogram has no entries in the
  fit range. The nuisances, rate parameters and control-region transfer factors that only the dropped process carries
  are not in the card (an lnN/shift whose processes all vanish is skipped; names are matched against the processes
  that are present).
* `error`: the build fails with `channel '<ch>' process '<p>': empty after the cuts (<reason>)`.
* An empty **signal** process is always an error. A channel left with only the signal builds (Combine accepts it).

A fit whose range reaches beyond the window (e.g. an endpoint fit over 98-110 for a 100-110 window) needs shape entries in
the part beyond the window. If the process is filled in the window but has none there, `drop` does **not** remove it
(it has events): the fit range is narrowed to the window with a warning, recorded as `narrowed_fit_ranges` (channel,
process, reason, fit_range) next to `dropped_processes`; `error` fails (the old behavior). To keep the extended range, take the
shape from histograms without the window's cut (`shape.hists`).

A process with no expected events in its channel window is dropped from the card by mu2ecombine; the builder records
`dropped_processes` (channel, process, reason) in `config_builder.json` and in the result metadata, and prints a warning.

## Inputs from a workflow step

In a Mu2eBO study an upstream histogram step (one Mu2eEvtAna file per sample) can feed the model declaratively. A sample then
gives `"input": "<pattern>"` **instead of** `files` (exactly one of the two):

```json
{"name": "dio", "input": "*dio*", "normalization": {"method": "ngen", "npot": 1.0e18, "rate": 3.0e-3}}
```

Contract facts: a Mu2eBO FileRef is `{name, uri, kind}` with no producing-step label, and the kit hands the builder only the
comma-joined paths (`file://` as a local path, `root://` unchanged) in the parameter `input_param` (default `hist_files`). So the
match is on the **file name**; there is no step-name matching. The rule, applied by `config_builder.resolve_inputs` (used by
the builder and by the kit `check`):

- A pattern with `*`, `?` or `[` is a glob (`fnmatch`, case sensitive) on the file's basename; a plain string matches as a
  substring of the basename. A pattern containing `/` is matched against the whole path instead.
- An input file may match only one sample (two matches: error naming the file and both samples). Make patterns disjoint
  (`*signal*`, `*dio*`); duplicate paths in the inputs count once.
- An enabled sample that matches no file is an error naming the sample and its pattern; a disabled sample
  (`enable.<s>=0`) may match nothing but still claims its files.
- Input files that no sample claims are an error naming them (`"allow_unused_inputs": true`, or the override, accepts them);
  inputs given to a config with no `input` samples are an error too. Input-fed samples without any inputs fail the build
  (validation without inputs passes: it only checks the config).
- `method: expected` needs exactly one matching file. `hist_dir` is not applied to input files; `files_mode` works as for `files`
  (several matches are pooled for `ngen` and are separate parts for `livetime`).
- The parameter name is `hist_files` unless the config or an override sets `inputs_param`. Through the kit, `check`/`submit`
  set `inputs_param` to the step's `input_param`, so a step needs no extra setting.

`examples/config_builder_inputs.json` is a complete example. Kit step (`kits.toml` / study):

```json
{"kit": "statkit", "params": {"builder": "mu2estat.config_builder", "config": "cfg_inputs.json", "task": "limits",
                              "scale.cosmics": "cosmics_scale"},
 "files_from": ["hist_signal", "hist_dio", "hist_cosmics"]}
```

By hand: `--build-param hist_files=/h/a.signal.root,/h/a.dio.root,/h/a.cosmics.root`. `describe_config` shows input-fed
samples as `files: "from input *dio*"` with `n_files: null`, adds an `inputs` entry (`param`, the input-fed samples,
`allow_unused_inputs`) and the knobs `hist_files` and `allow_unused_inputs`. The kit `check` fails before a job exists if a
sample finds no input, an input finds no sample, or no inputs were given.

## Discovering knobs

`python -m mu2estat describe-config cfg.json [--json out.json]` (MCP tool `describe_config`, Python
`config_builder.describe_config(cfg)`) lists, for that config only, the samples, channels, uncertainties and every valid
override key; knobs that make no sense are left out (no `exposure.dio` for an `ngen` sample, `livetime_scale` only if a sample
is livetime-normalized, `signal_scale` only if there is a signal, global `window_*` only if a channel is not `fixed_window`).
Each knob has `key`, `type` (`float`, `bool`, `str`), `value` (what the config has now; `null` if the config has none, e.g. the
global window keys, which take the value per channel, or an asymmetric lnN, whose `up`/`down` are in `current`), `meaning`
and `touches`. For `examples/config_builder_example.json` (abridged):

```text
scale.signal         float 1.0      sample signal           npot.signal      float 1e+18  sample signal
enable.signal        bool  True     sample signal           rate.signal      float 1e-14  sample signal
scale.cosmics        float 1.0      sample cosmics          exposure.cosmics float 1e6    sample cosmics (seconds)
enable.rpc           bool  False    sample rpc              npot.rpc, rate.rpc, scale.dio, npot.dio, rate.dio, ...
window_lo.sr         float 100.0    channel sr              window_lo.cr     float 80.0   channel cr
window_lo            float None     channels sr             (also window_hi, bin_width; not applied to the fixed_window cr)
signal_scale         float 1.0      samples signal          livetime_scale   float 1.0    samples cosmics
lnN.cosmics_norm     float 1.3      lnN cosmics_norm        lnN.rpc_norm 1.5, lnN.signal_eff 1.05, mc_stats (bool), hist_dir (str)
```

```json
{"key": "exposure.cosmics", "type": "float", "value": 1000000.0, "meaning": "exposure in seconds the sample is normalized to (> 0)",
 "touches": "sample cosmics", "unit": "s"}
```

`python -m mu2estat validate-config cfg.json scale.cosmics=1.2 ...` (MCP `validate_config(config, overrides)`) checks the config
and the overrides without ROOT or building anything: exit status 1 and one `PROBLEM:` line per problem naming the key path
(`--json PATH` writes `{ok, problems, message}`). Through the Mu2eBO kit, `check` runs the same validation for
`builder: mu2estat.config_builder` steps and `describe(params)` returns the knobs as `builder_knobs`, so a study can map its
numeric knobs to these keys (`params: {"scale.cosmics": "cosmics_scale"}`).
Every override the builder accepts for a config is listed, including the shape and rate treatments (`shape_combine`, `params`, `rate_from`,
`rate_scale` for processes with a `rate` block, `prior.<nuisance>` for the config's shape nuisances), the envelope and data knobs
and `counting`/`counting_window.<channel>`; a test (`tests/test_model_tools.py`) keeps the list and the parser in step.

## Limits of the schema

Channels are 1D (one histogram path each). One process can feed several channels, but each process is one histogram per
channel: a signal with several final-state components (e.g. a BNV signal split by decay mode) is several samples. Time or
2D observables and `Pdf` shapes are not described by the config; use a hand-written builder
for them (see `docs/workflow.md`).
