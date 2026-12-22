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
2. **Signal region.** Only entries with the observable (`observable`, default `trk_p`) inside `window` count (default: the
   observable range of the config's channel for the set). A background taken as flat in the observable (`flat_samples`, e.g.
   cosmic rays) is read over the wider `flat_window` and scaled by the width ratio (`window` / `flat_window`): its efficiency
   is measured on more events. With `sidebands` ([[lo, hi], ...]) the background events in the sidebands carry sideband
   weights, and the figure of merit uses the background uncertainty of a sideband estimate: B_eff = B (1 + rel^2 B) with
   rel = `sideband_extrap` / sqrt(max(N_sideband, 1)); `sideband_extrap` has no default (it comes from the background model).
3. **Search** (the vendored core, `mu2estat/_optcore.py`): a greedy path (each step tightens the variable with the best
   figure-of-merit gain per signal lost, at most `step` of the signal per step, until the signal efficiency is below
   `end_eff`), `n_random` randomized greedy starts (a random one of the top 3 moves per step), user `seeds`, each refined by
   a local search (tighten, loosen, loosen-then-tighten); optionally `n_grid` random cut sets for the efficiency-rejection
   scan. With `split` (default) the even-numbered events train and the odd ones test, each half weighted by 2: candidates are
   ranked by the **test** figure of merit; all three (train, test, all events) are reported.
4. **Output** in the work directory: `candidates.json`, `selections.json`, `result.json`.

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
* `condition` (one-sided cuts): `mode` `or` = the cut only acts where the condition is false, `(cond || cut)`; `and` =
  `(cond && cut)`. Predicates `min max gt le eq ne` on a variable or branch. (The legacy `or_cond`/`and_cond`.)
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

## Outputs

* `candidates.json`: `set`, `window`, `samples` (entries, kept, sum of weights), `baseline` (no cuts), `settings`, and the
  ranked `candidates`: `cuts` (variable, type, edges), `fom_train`, `fom_test`, `fom_full`, `s`, `b` (all events),
  `s_train`... , `eff` (signal efficiency), `yields` per sample, `cpp` (the cut as a C++ expression for `selection_test`),
  `json_cuts`, `set_id`, and with `check_top_n` the `check` results. `grid` with `n_grid`.
* `selections.json`: a `mu2eevtana.selections/1` file, one set per candidate (ids `first_id`, `first_id + 1`, ...; names
  `<name_prefix>1` ...) with `"trk"` and `"trs"` in `hists`, validated by Mu2eEvtAna's loader before it is written. A tree
  holds the candidates that already passed the built-in selection of the set that was optimized, so the JSON set must repeat
  that selection: give `base_selections` (a selection file) and `base_set` (id or name) and their cuts come first; without
  them only the optimized cuts are written (and the task warns). Edges are written at full precision (`> edge` as `gt`,
  `< edge` as `max`; a scalar `veto` as an `any` of two cuts), so the JSON set selects exactly the candidates of the optimizer.
  Non-finite values never pass, as in the optimizer.
* The C++ strings: `(trk_qual > 0.3) && (Sum(trk_upstream_dts >= 40 && trk_upstream_dts <= 110) == 0) && ...`, for
  `selection_test` ([selection_test.md](selection_test.md), array cuts use the VecOps helpers).

## Task

```bash
python -m mu2estat run optimize_selection --model cfg.json --out work \
    --param variables=vars.json --param window=102.5,105 --param top_n=5 --param first_id=9500 \
    --param base_selections=my_selections.json --param base_set=75 --param check_top_n=1
```

The same parameters go through the MCP `run_task` tool and the Mu2eBO kit. Metrics: `fom_train`, `fom_test`, `fom_full`, `s`,
`b`, `eff`, `fom_baseline`, `n_candidates` (of the best candidate), with `check_top_n` also `limit_exp_0_c<rank>`,
`best_limit_exp_0`, `limit_exp_0`.

**`check_top_n`** (default 0) checks the best N candidates with `selection_test` (re-fill of the histograms from the trees,
model of the config, Asimov limit) into `<out>/check_c<rank>/`. The sample files are re-filled for all N candidates in one
pass (one event loop per input file) into minimal files (only the Norm tree, the set records, the new sets and the
directories the config reads: a small fraction of the input size), and the models and limits run `jobs` at a time
(default 2, at most 8; one process and one Combine thread each). Keep the total core budget in mind when raising `jobs`. The checks build the models with `plots=0` (no pre-fit figures; add `plots=1` to `overrides` to get them), which changes no number. A candidate whose cut fails does not stop the others. The refill uses a free
set number (`check_out_set`, default the first unused from 5000). The ranking of the optimizer is by the test figure of
merit; the limits of the checks are the final judge (the figure of merit counts only the signal region window).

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
* A variable is optimized as one cut (one window or one edge pair); conditions are for one-sided cuts only.
* The search is local and randomized (fixed seeds): different `n_random`, `step`, ranges give different optima; compare
  candidates on the test half and with the limit checks. Statistically poor backgrounds (a few weighted entries in the window)
  produce cuts that tune to fluctuations: use `flat_samples` or a wider window.
* The array scans need `step` to divide the range into at most 4000 cells; memory is O(cells^2) per scan.
* Single process (no parallel multi-start).
