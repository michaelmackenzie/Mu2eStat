# Config-driven model builder

`mu2estat.config_builder` builds a Combine model from a JSON file, so an ordinary analysis needs no hand-written builder.
Selections and cuts stay in the Mu2eEvtAna JSON; the builder only reads histograms and `Norm` trees from the Mu2eEvtAna
files and applies the normalizations you state. **Every number comes from the config or an override: there are no default
physics values**, and a missing N(generated) or livetime is an error (nothing is estimated).

```bash
python -m mu2estat.config_builder --validate cfg.json scale.cosmics=1.2       # schema + overrides, no ROOT files needed
python -m mu2estat build --builder mu2estat.config_builder --out out/model \
    --build-param config=cfg.json --build-param hist_dir=/path/to/hists --build-param scale.cosmics=1.2
python -m mu2estat run limits --builder mu2estat.config_builder --out out/lim \
    --build-param config=cfg.json --build-param enable.rpc=1
```

The same `config=...` and override parameters work through the MCP server and the Mu2eBO (`statkit`) builder path.
`examples/config_builder_example.json` is a complete signal-region + control-region example (its numbers are placeholders).
In Python: `config_builder.make_model(cfg, **overrides)` returns `(Model, info)`; `build(outdir, config=..., **overrides)`
writes the model plus `config_builder.json` (expected window yields per channel and process, per-file weights, overrides).

## Schema (`"schema": "mu2estat.config_builder/1"`)

Unknown keys are errors that name the key path (`channels[sr].observable.lowedge: unknown key`); all problems are listed.

| key | meaning |
| --- | --- |
| `name` | model name |
| `hist_dir` | optional directory prepended to relative file names (override `hist_dir`); absolute paths and URLs are used as is |
| `poi` | `{"range": [lo, hi], "reference": {"value": x, "label": "..."}}`; `reference` (e.g. the BR at r=1) is only recorded in `config_builder.json` |
| `samples[]` | `name`, `files` (list, summed), `signal` (default false), `enabled` (default true), `scale` (default 1), `title`, `files_mode`, `normalization` |
| `channels[]` | `name`, `hist` (path inside `Ana/Hist`, e.g. `trk_40/obs`), `observable` `{name, lo, hi, bin_width, title}`, `processes`, `fixed_window`, `title` |
| `channels[].processes[]` | `sample`, `name` (default: the sample name), `hist` (overrides the channel's), `variations` |
| `rate_params[]` | `name`, `processes`, `channels` (default `*`), `init`, `range`: a free factor shared by the matching processes of several channels (a control-region constraint) |
| `uncertainties.lnN[]` | `name`, `kappa` or `up`+`down`, `processes`, `channels` |
| `uncertainties.shape_shift[]` | `name`, `shift`, `stretch`, `about`, `processes`, `channels`, `axis` (as `Model.shape_shift`) |
| `uncertainties.unconstrained` | list of nuisance names given a flat prior |
| `uncertainties.mc_stats` | `true`/`false` or `{enabled, auto, threshold, min_rel}`; absent = the `Model` default (log-normal per process, autoMCStats off) |

**Normalization** (`samples[].normalization`):

- `{"method": "ngen", "npot": N, "rate": r}`: weight = `npot * rate / N(gen)`, N(gen) from the Norm tree (`ngen_ok` must be 1).
- `{"method": "livetime", "exposure": seconds}`: weight = `exposure / simulated cosmic livetime` (`live_ok` must be 1).
- `{"method": "expected", "events": N}`: the full dataset's expected events; histograms scale by `N / events seen`. Use it only
  when you state the number explicitly (one file).

`files_mode`: `pooled` (default for `ngen`: the files are chunks of one dataset, N(gen) is summed) or `parts` (default
for `livetime`: each file is its own part, e.g. the target/outside split cosmics, each normalized to the exposure with its own
livetime). The sample's `scale` (and `signal_scale`/`livetime_scale`) multiplies the weight afterwards.

**Variations** (`processes[].variations[]`) become shape nuisances of that process: `{"name": n, "systematic": "Scale",
"set": 40}` reads the Mu2eEvtAna `sys_<set>` histograms by systematic name, or `{"name": n, "up": "sys_40/obs_1",
"down": "sys_40/obs_2"}` names the histograms (relative to `Ana/Hist`). Both are normalized like the nominal histogram.

**Observables**: channels with different range or binning need different observable names (`p_sr`, `p_cr`); the
validator checks this. The histogram in the file may be finer and wider than the window; its bin width must divide the
window.

## Overrides (flat scalars, for the CLI, MCP and Mu2eBO)

| override | effect |
| --- | --- |
| `scale.<sample>=x` | multiplies that sample only (`scale.cosmics=1.2`: +20% cosmics per unit live time) |
| `exposure.<sample>`, `npot.<sample>`, `rate.<sample>`, `expected.<sample>` | replace the config number (only for samples with that method) |
| `lnN.<name>=kappa` | replaces a symmetric or asymmetric lnN with this kappa |
| `enable.<sample>=0/1` | switch a sample (and its lnN/rate-param entries) off or on; a new background is added to the config with `"enabled": false` |
| `window_lo`, `window_hi`, `bin_width` | window of every channel except `"fixed_window": true` ones; `window_lo.<channel>` etc. always applies to that channel |
| `signal_scale` | multiplies the signal samples |
| `livetime_scale` | multiplies every livetime-normalized sample (not the `ngen` ones, signal included) |
| `hist_dir`, `mc_stats=0/1` | as in the config |

An unknown sample, channel, uncertainty name or override key is an error.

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

## Limits of the schema

Channels are 1D (one histogram path each). One process can feed several channels, but each process is one histogram per
channel: a signal with several final-state components (e.g. a BNV signal split by decay mode) is several samples. Time or
2D observables, fitted PDFs (`Fit`, `Pdf`, `Envelope`) and data histograms are not described by the config; use a hand-written builder
for them (see `docs/workflow.md`).
