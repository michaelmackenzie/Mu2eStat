# Cut optimization on the per-event trees

`mu2estat.optimize` and the task `optimize_selection` search the cuts that maximize a figure of merit, on the per-event
trees `Ana/Hist/trs_<set>/tree` that Mu2eEvtAna writes next to the histograms (built-in sets, and JSON sets with `"trs"` in
their `hists`). It replaces `optimize_selection_fast.C` of the old workflow: the algorithms are the same, the inputs and
outputs are generic (the config of the model, JSON selections).

## What it does

1. **Samples and weights** come from the model's config-builder JSON config (the `model` of the task, as for
   `selection_test`): every enabled sample with `files`, the `signal` flags (signal = flagged samples, background = the
   others), and the weight of each tree entry = tree `weight` (the fill weight of the set's histograms) x the sample
   normalization the config builder uses (`config_builder.sample_parts`: N(gen) / livetime from the Norm trees, or the
   explicit numbers of the config, `scale`, `signal_scale` override ...). A missing count or weight is an error: nothing is
   estimated. `input`-fed samples are refused (give `files`). Signal yields are at the config's reference signal
   normalization, so S/sqrt(B) is a ranking, Asimov Z / Punzi / expected UL depend on the absolute scale.
2. **Fixed preselection and thinning** (before anything is counted; see below): the fixed cuts apply to all samples, the
   efficiencies are relative to them; `max_entries` thins a sample with its weights preserved.
3. **Signal region.** Only entries with the observable (`observable`, default `trk_p`) inside `window` count (default: the
   observable range of the config's channel for the set). A background taken as flat in the observable (`flat_samples`, e.g.
   cosmic rays) is read over the wider `flat_window` and scaled by the width ratio (`window` / `flat_window`): its efficiency
   is measured on more events. With `sidebands` ([[lo, hi], ...]) the background events in the sidebands carry sideband
   weights, and the figure of merit uses the background uncertainty of a sideband estimate: B_eff = B (1 + rel^2 B) with
   rel = `sideband_extrap` / sqrt(max(N_sideband, 1)); `sideband_extrap` has no default (it comes from the background model).
4. **Search** (the vendored core, `mu2estat/_optcore.py`): a greedy path (each step tightens the variable with the best
   figure-of-merit gain per signal lost, at most `step` of the signal per step, until the signal efficiency is below
   `end_eff`), `n_random` randomized greedy starts (a random one of the top 3 moves per step), user `seeds`, each refined by
   a local search (tighten, loosen, loosen-then-tighten); optionally `n_grid` random cut sets for the efficiency-rejection
   scan. With `split` (default) the even-numbered events train and the odd ones test, each half weighted by 2: candidates are
   ranked by the **test** figure of merit; all three (train, test, all events) are reported.
5. **Output** in the work directory: `candidates.json`, `selections.json`, `result.json`.

## Variables

A declaration is a JSON object; the task takes a list of them (`variables`, as JSON text or the path of a JSON file).

```json
[{"var": "trk.trkqual", "type": "lower",  "range": [-1.5, 1.5]},
 {"branch": "trk_rmax",  "type": "both",   "range": [350, 750]},
 {"var": "trk.nactive", "type": "discrete", "range": [10, 60], "side": "lower"},
 {"var": "trk.pid",     "type": "lower",  "range": [-1.5, 1.5], "condition": {"var": "trk.cluster_e", "le": 0, "mode": "or"}},
 {"var": "trk.upstream_dts", "type": "veto_window", "range": [-100, 400], "step": 5}]
```

* `var` is a Mu2eEvtAna selection variable (`python Mu2eEvtAna/python/selection_config.py --variables`), `branch` a tree
  branch; the alias table of Mu2eEvtAna (`TREE_ALIASES`) links the two. A variable or branch without a partner is **refused**
  (with the reason), because the result has to be a selection file. For a quantity that a variable computes from several
  branches give both: `{"var": "trk.n_st_inter", "expr": "trk_nst_down + trk_nst_up", ...}` (`expr` is an expression of
  tree branches with `+ - * /`; the user vouches that it equals the variable).
* `type`: `lower` keep x > edge, `upper` keep x < edge, `both` a window (x > lo and x < hi), `veto` (scalar: keep x < lo or
  x > hi, the window moves inside `range`), `discrete` (integer-valued, `side` lower|upper|both, edges on half integers),
  `veto_window` (see below).
* `range` is the search range, and the limits of the range are cuts too: entries outside it never pass a `lower`/`upper`/
  `both` cut that is applied, so give a range wider than the data when no value should be lost (e.g. [-1.5, 1.5] for a score).
* `condition` (any cut type: one-sided, `both`, `veto`, `veto_window`, `discrete`): `mode` `or` = the cut only acts where
  the condition is false, `(cond || cut)`; `and` = `(cond && cut)`. Predicates `min max gt le eq ne` on a variable or
  branch. (The legacy `or_cond`/`and_cond`; the legacy `trk_ep` and `trk_dt` windows are `both` with an `or` condition on
  `trk.cluster_e <= 0`.) Events that always pass (`or`, condition true) are a constant of the scans of a window; events that
  never pass (`and`, condition false) are dropped from them. The JSON form is `{"any": [cond, cut]}` / `{"all": [cond, cut]}`,
  the C++ form `((cond) || (cut))`.
* A cut on a variable declared twice needs distinct `name`s.

### Arrays and veto windows

The trees hold, per candidate, **arrays** (`std::vector<float>`) with every partner within |dt| < 1000 ns:
`trk_upstream_dts` (`trk.upstream_dts`), `trk_multitrk_dts` (`trk.multitrk_dts`), `trk_crv_raw_dts` (`crv.dt`),
`trk_crv_dts` (`crv.prop_dt`). A **veto window** [lo, hi] keeps the candidates with *no* entry in it (closed window), JSON
`{"var": "trk.upstream_dts", "quant": "none", "min": lo, "le": hi}`. It must be declared `veto_window` with a `step`
(the grid; (hi - lo of the range) / step cells). All windows of the grid are evaluated at once for the current other cuts
(a two-dimensional cumulative table, no loop over events), and a step takes the best window that contains the current one
within the signal-loss budget; the local search may replace it by the best window of the whole grid or drop it.
The scalar nearest-partner branches (`trk_upstream_dt` ...) should **not** be used for windows: a partner outside the window
can be nearer than one inside it. Histogram files made before the arrays existed lack the branches: a variable that needs a
missing branch is an error naming it; scalar variables still work on those files.

## Fixed preselection

`preselection` (default **`legacy`**) are cuts applied to every sample before the optimization (they are not optimized): the
efficiencies, baseline and figures of merit are relative to them, exactly as the preselection of `optimize_selection_fast.C`.
They are written into every JSON set (after the `base_selections` cuts, before the optimized ones; named `<name_prefix>_pre_<name>`),
into the C++ refill strings of the candidates (`cpp` = preselection && optimized cuts; `cpp_optimized` = the optimized cuts
only) and into `candidates.json` (`preselection`: C++ and JSON form of every cut, the cuts that are tree only, the flavour; and
per sample `entries`, `read`, `preselected`, `kept`).

* `legacy` = the macro's fixed cuts, in tree-branch form (JSON form in brackets):
  `charge` `trk_charge < 0` for `mumem` (`> 0` for `mumep`; `trk.charge`), `weight` `weight > 0` (tree only: the JSON sets have no
  weight cut), `trigger` `trig_apr_TrkDe_75m70p_D0200 || trig_cpr_TrkDe_75m70p_D0200` (`evt.trigger`: the JSON form is the
  analyzer's APR-or-CPR decision, which equals the two paths only if the analyzer is configured with them), and for `mumem` only
  `opa` `trk_opa == 0` (`trk.opa_inter`), `ntsda` `trk_ntsda == 0` (`trk.tsda_inter`), `t0` `trk_t0 > 500` (`trk.t0`), and the closest-CRV
  tag veto `!(0 < trk_crv_raw_dt < 150)` (`trk.crv_raw_dt`; the macro applies it only to sets without a CRV veto of their own, for
  a set that has one it never removes anything).
* `flavour` (`auto`, `mumem`, `mumep`) chooses the charge sign and the mumem-only cuts. `auto` reads it from the **signal sample
  names** (a name containing `mumem` or `mumep`); when that is ambiguous the run stops with an error (give `flavour`, or
  `preselection=none`): the charge sign is never guessed.
* `none` (or `[]`): no fixed cuts. A **list** replaces the defaults; the string `"legacy"` inside it expands to them, so
  `["legacy", {"name": "mine", "var": "trk.d0", "gt": -100}]` extends them. To drop one cut, write the list out.
* A cut is `{"name"?, "var"|"branch", min|max|gt|le|eq|ne ...}` (one leaf; `var` and `branch` are converted through the alias
  table, an unmapped one is refused), `{"any": [...]}`, `{"all": [...]}`, `{"not": ...}`, or `{"name", "tree": <branch item>, "json":
  <variable item> | null}` for a cut with no alias (`json: null` = tree only, not written to the selection file).
* The trees hold the candidates that already passed the built-in selection of the optimized set, so with `base_selections`/`base_set`
  the sets are: base set cuts, then the preselection, then the optimized cuts. Use the base set for the analysis selection, the
  preselection for the fixed extra cuts of the optimization. A preselection cut that the base set already has is redundant,
  not wrong. Preselection branches missing from a tree (e.g. an older file without the trigger branches) are an error naming them.

## Sub-sampling

`max_entries` thins the samples with the weights preserved: a number (signal samples only; the legacy macro used 100000), or an
object `{"signal": n, "background": m, "all": k, "<sample>": j}` (a sample name wins over the groups). The **first n entries** of the
sample's `trs` tree (over its files in the order of the config, before the preselection, like the macro's `CopyTree(..., max_events)`)
are read and their weights multiplied by N_total / n, which makes it deterministic and cheap (only those entries are read).
Samples with at most n entries are untouched. `candidates.json` `thinning` lists, per thinned sample, `entries_total`, `entries_used`,
`weight_scale` and the method. The first entries are an unbiased sample only if the tree is not ordered; the even/odd train/test
split still uses the event numbers. Default: no thinning. The full-signal search time is linear in the events (1.8M signal events:
about 15 minutes; 100000: tens of seconds).

## Outputs

* `candidates.json`: `set`, `window`, `samples` (entries, kept, sum of weights), `baseline` (no cuts), `settings`, and the
  ranked `candidates`: `cuts` (variable, type, edges), `fom_train`, `fom_test`, `fom_full`, `s`, `b` (all events),
  `s_train`... , `eff` (signal efficiency), `yields` per sample, `cpp` (the full refill cut for `selection_test`: preselection && optimized cuts; `cpp_optimized` without the preselection),
  `json_cuts`, `set_id`, and with `check_top_n` the `check` results. `grid` with `n_grid`.
* `selections.json`: a `mu2eevtana.selections/1` file, one set per candidate (ids `first_id`, `first_id + 1`, ...; names
  `<name_prefix>1` ...) with `"trk"` and `"trs"` in `hists`, validated by Mu2eEvtAna's loader before it is written. A tree
  holds the candidates that already passed the built-in selection of the set that was optimized, so the JSON set must repeat
  that selection: give `base_selections` (a selection file) and `base_set` (id or name) and their cuts come first; without
  them only the optimized cuts are written (and the task warns). Edges are written at full precision (`> edge` as `gt`,
  `< edge` as `max`; a scalar `veto` as an `any` of two cuts), so the JSON set selects exactly the candidates of the optimizer.
  Non-finite values never pass, as in the optimizer.
* **Legacy-style outputs** (parameter `outputs`, comma list of `roc`, `validation`, `summary`, `strings`, or `all` (default) / `none`;
  all listed in the result `files`), the content of what `optimize_selection_fast.C` writes and prints:
  * `roc.png`: background rejection and the relative figure of merit (train solid, test dashed, each scaled by the train maximum)
    along the greedy path vs signal efficiency; `roc_grid.png`: the efficiency-rejection plane with the `n_grid` random points, the
    path (train, test) and the top candidates (numbered stars). Written by matplotlib (Agg), PNG only.
  * `cut_validation.txt`: the greedy path with efficiency, figure of merit gain and rejection of both halves (the legacy file
    `cut_validation.txt`); `cut_validation_c<rank>.txt` per top candidate: for each cut the yield and efficiency (relative to the
    preselection) of every sample with all the *other* cuts (`n_minus_1`) and cumulatively (cuts in the variable order), for all
    events and the train/test halves (each half estimates the full yield). The same data are in `candidates.json`
    (`candidates[].validation`, and `path` for the greedy path).
  * `cut_strings.txt` (path: efficiency, background fraction, gain, cut string) and `top_candidates.txt` (ranked candidates with
    their full selection strings).
  * `summary.txt`: the setup, preselection, samples, baseline, path, candidate table, best selection with per-sample yields and
    the cross-check result.
* **Tree cross-check** (`crosscheck_top_n`, default 1, 0 = off): S, B and the per-sample yields of the best N candidates (and of
  the preselection alone) are recomputed with ROOT RDataFrame straight from the `trs` trees (same entries as loaded, thinning
  included) using the candidate's C++ `cpp` string, the window and the tree weights, and compared with the numpy result
  (`crosscheck.txt`, `candidates[].crosscheck`, metadata `crosscheck_ok`, `crosscheck_max_rel_diff`). A relative difference
  above 1e-6 is flagged with a task warning ("tree cross-check MISMATCH"): the C++ strings that `selection_test` uses would then not
  select what the optimizer evaluated. Sideband weights are not checked (the real background yield is). Needs ROOT; without it a
  warning is given and the other outputs are written.
* The C++ strings: `(trk_qual > 0.3) && (Sum(trk_upstream_dts >= 40 && trk_upstream_dts <= 110) == 0) && ...`, for
  `selection_test` ([selection_test.md](selection_test.md), array cuts use the VecOps helpers).

## Task

```bash
python -m mu2estat run optimize_selection --model cfg.json --out work \
    --param variables=vars.json --param window=102.5,105 --param top_n=5 --param first_id=9500 \
    --param base_selections=my_selections.json --param base_set=75 --param check_top_n=1 \
    --param flavour=mumem --param max_entries=100000     # legacy-like: its preselection (default) and 100k signal
```

The same parameters go through the MCP `run_task` tool and the Mu2eBO kit. Metrics: `fom_train`, `fom_test`, `fom_full`, `s`,
`b`, `eff`, `fom_baseline`, `n_candidates` (of the best candidate), with `check_top_n` also `limit_exp_0_c<rank>`,
`best_limit_exp_0`, `limit_exp_0`.

**`check_top_n`** (default 0) checks the best N candidates with `selection_test` (re-fill of the histograms from the trees,
model of the config, Asimov limit) into `<out>/check_c<rank>/`. The sample files are re-filled for all N candidates in one
pass (one event loop per input file) into minimal files (only the Norm tree, the set records, the new sets and the
directories the config reads: a small fraction of the input size), and the models and limits run `jobs` at a time
(default 2, at most 8; one process and one Combine thread each). Keep the total core budget in mind when raising `jobs`. The checks build the models with `plots=0` (no pre-fit figures; add `plots=1` to `overrides` to get them), which changes no number. A candidate whose cut fails does not stop the others. **The checks use the full statistics:** `max_entries` thins only the scan; the check refills the complete trees (preselection and cuts applied as a shared filter, so only the surviving entries are read further, no selected trees are written) and the result reports `check_statistics`. Raw r0103 mumem benchmark (5 checks, 2 jobs): 346 s and 5.9 GB before, ~90 s and 1.1 GB now, limits unchanged. The refill uses a free
set number (`check_out_set`, default the first unused from 5000). The ranking of the optimizer is by the test figure of
merit; the limits of the checks are the final judge (the figure of merit counts only the signal region window).
A background that a tight candidate leaves empty is dropped from the check model with a warning (`candidates[].check.dropped_processes`,
`narrowed_fit_ranges`; see "Empty processes" in config_builder.md); `overrides` of `empty_process=error` makes it fail instead.

Python:

```python
from mu2estat import optimize as op
specs = op.parse_variables([{"var": "trk.trkqual", "type": "lower", "range": [-1.5, 1.5]}])
ds = op.load_dataset("cfg.json", specs, window=[102.5, 105.])
res = op.optimize(ds, fom="s_over_sqrt_b", top_n=5)
doc = op.selection_json(res["candidates"], first_id=9500)       # validated selection dict
mask = op.selection_mask(doc, 9500, arrays)                     # evaluate a set on tree arrays through the alias table
```

## Figures of merit

`s_over_sqrt_b` (default; 0 for S <= 0 or B <= 0), `asimov_z` = sqrt(2((S+B) ln(1+S/B) - S)), `punzi` = S/(1.28/2 + sqrt(B)),
`expected_ul` = S / N_UL(B), N_UL the mean expected 90% CL CLs upper limit on the number of signal events (Poisson, averaged
over background-only outcomes; tabulated in log10 B, interpolated above B = 1000 within 1e-5). They agree with the legacy
macro's functions (exactly up to B = 1000).

## Limitations

* Only the signal-region count enters the figure of merit: no shape, no systematic uncertainties (use `check_top_n`).
* Variations (`sys_<set>`) and other trees (`trs` of control regions) are not used; the cuts are on the nominal tree.
* A variable is optimized as one cut (one window or one edge pair); a `condition` applies to that cut as a whole.
* The search is local and randomized (fixed seeds): different `n_random`, `step`, ranges give different optima; compare
  candidates on the test half and with the limit checks. Statistically poor backgrounds (a few weighted entries in the window)
  produce cuts that tune to fluctuations: use `flat_samples` or a wider window.
* The array scans need `step` to divide the range into at most 4000 cells; memory is O(cells^2) per scan.
* Single process (no parallel multi-start).
