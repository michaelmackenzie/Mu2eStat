# Selection test: tighten a cut without re-running Mu2eEvtAna

`mu2estat.refill` and the `selection_test` task use the per-event trees that Mu2eEvtAna writes next to the histograms
(`Ana/Hist/trs_<set>/tree`, one entry per selected track, with the `weight` the histograms of the set were filled with).
An extra cut on a tree is applied, the histograms of a **new set** are re-filled from the surviving entries, and the
model of the existing config is built from the new set and run through `limits`.

## What it does

For every input histogram file `ConvAna.<func>.<dataset>.m<mode>.root` and every spec `{in_set, out_set, cut}`:

* the output file (same name and relative path in the output directory) is, with `keep="all"` (the default of
  `refill.refill` and of the standalone use), a **copy** of the input, so every other directory and `Ana/data/Norm` are
  unchanged; with `keep="minimal"` (the default of the task `selection_test`) it holds only `Ana/data` (the Norm tree),
  `Ana/sets` and `Ana/selection_config`, the histogram directories listed in `keep_sets` (names such as `trk_10` or
  set ids) and, for the task, the directories the config reads, plus the new items below. Minimal files are a small
  fraction of the input size (the trees and unused sets are not copied). Always written:
* `Ana/Hist/trk_<out_set>/`: the histograms of the table below, re-filled from the entries of `trs_<in_set>/tree` that
  pass `cut`, with the tree `weight`, the binning and bin labels of `trk_<in_set>`, under/overflow included;
* `Ana/Hist/trs_<out_set>/tree`: the selected entries (all branches), so refills can be chained and the tree can be used
  as the input of an optimization;
* `Ana/refill_<out_set>` (TNamed): the provenance as JSON (`in_set`, `out_set`, `cut`, source file).

Histograms of `trk_<in_set>` that are not in the table are **not** written to `trk_<out_set>` (they are listed in the
report under `not_refilled`). A config that reads one of them for the new set is refused with the list.

The **cut** is a C++ expression of the tree branch names (the same syntax as a TTreeFormula cut of the old
`selection_test.py`), e.g. `trk_t0 > 700 && trk_qual > 0.8`. It is ANDed with the set's own selection, which is already
applied in the tree, so it can only tighten it. Unknown names are an error, checked against the branches of the tree before
any event is read (the branches are those of Mu2eEvtAna's `Tree_t`; the error message lists them). Sets with a tree are the built-in sets 40/43/45/75/81 (+1000..+7000, the CRV-tagged copies) and the
JSON-configured sets that have `"trs"` in their `hists` (these can be refilled as `in_set` too).

Checks per file and spec: the sum of weights and the entries of the tree (all entries, before the cut) are compared with
the integral **including under/overflow** and the entries of `trk_<in_set>/p`; a mismatch is reported in `warnings` (the
tree is then not the input of the histograms). A tree without a `weight` branch is an error (no weight is ever
substituted). An `out_set` that already exists in a file is an error unless `overwrite` is set.

**Array branches.** Some branches hold several values per candidate (`std::vector<float>`: `trk_upstream_dts`,
`trk_multitrk_dts`, `trk_crv_raw_dts`, `trk_crv_dts`, every partner within 1000 ns). RDataFrame reads them as `RVec`s, so a
cut uses the ROOT::VecOps helpers (`Sum`, `Any`, `All`, `Max`, `Min`, `Mean` ... are accepted in the cut). A veto window
"no entry in [40, 110]" is `Sum(trk_upstream_dts >= 40 && trk_upstream_dts <= 110) == 0`; `Any(...)` / `All(...)` also work.
The array branches are kept in the re-filled tree, so refills can be chained. Histogram files made before the array branches
existed do not have them (an unknown branch is an error; use the scalar nearest-partner branches there, which cannot express
a window on every partner). The task `optimize_selection` writes its cuts in this form ([optimize.md](optimize.md)).

## Keep modes

A re-filled copy of a multi-GB Mu2eEvtAna file is mostly dead weight for the limit: the model reads a handful of histogram
directories and the Norm tree. `refill(..., keep=)` chooses what the output holds:

| `keep` | output file |
|---|---|
| `"all"` (default of `refill`) | byte copy of the input + the new sets (as above) |
| `"minimal"` (default of `selection_test`) | a **new** file with only: every object under `Ana/data` (`Norm`, `evtana`, ...), the TNamed records `Ana/sets` and `Ana/selection_config`, the new `trk_<out>/`, `trs_<out>/tree` and `Ana/refill_<out>`, and the `Ana/Hist` directories of `keep_sets` |

`keep_sets` (minimal only; an error with `"all"`) is a list of directory names (`"trk_10"`) or set ids (`75`: every
`trk_/trs_/sys_/evt_/crv_75` that exists, at least one must). An entry that matches no directory of the file is an error, and
so is a `keep_sets` with `keep="all"`; entries naming the new sets are ignored (the refill makes them). It may also be a dict
`{input file: list}` for per-file lists. The directory structure is preserved; histograms are written as they are and
trees are copied with `CloneTree`; the new file uses the compression of the input.

`selection_test` derives the directories from the config itself: `config_builder.config_hist_dirs(cfg, overrides)` gives,
per sample, the `Ana/Hist` directories that building the model reads from that sample's files: the process histogram, `shape.hists`,
the `tail` truth and response, `rate.from` and `rate.scale_from`, `rate_fallback`, variation `up`/`down` paths and the
`sys_<set>` of the systematics, and data fed from a sample; after the overrides (`tail.<ch>.<p>=0`, `shape_hists.*`,
`enable.<sample>=0`, `prior.<name>=off` ...). Each input file keeps the union over the samples that use it, plus the task's
`keep_sets` (extra names or ids, comma separated). A reference whose directory cannot be derived (no `<kind>_<set>/` prefix) or
a histogram path anywhere in the config that the walk did not account for is an **error**, never silently dropped (use
`keep=all` then). `sys_<set>` of a re-filled set (`copy_variations`) is read from the input and written as `sys_<out>`.
The Norm tree reader (`Mu2eEvtAnaFile.norm`), `config_builder` and `mu2ecombine` read minimal files like full ones; the limits
are identical (tested bin by bin and on the limits). The savings are the input's size minus a few directories: for the
MDC2025bi test (set 75) the files are a few percent of the input (numbers in the fast-checks validation notes).

## Several cuts in one pass

`refill.refill_multi(files, plans, base_dir)` takes a list of plans `{outdir, specs, [copy_variations], [keep],
[keep_sets], [trees]}` and reads each input file once: the cuts of all plans are columns of **one RDataFrame** per input tree (JIT
once). The cuts are evaluated for every entry, but only the entries that pass **at least one** of the cuts (a shared filter
applied before everything else) are read further: the histogram inputs are one `AsNumpy` over those entries, and the selected
trees (if wanted) are lazy snapshots of them. `trees=False` (the default of `check_candidates`, whose models read only
histograms) writes no `trs_<out_set>` tree at all: copying the selected 81-branch trees was ~half of the check stage on a 2.8M-entry
signal tree. The only whole-tree quantities (entries, sum of weights for the sanity check, the t0err verification) are
booked lazily in the same loop, so memory is bounded by the surviving entries and the few columns the histograms need.
The histogram fills go through a small C++ helper (`FillN` on buffer addresses): PyROOT keeps a reference to every array passed to
`FillN` (~22 MB per histogram and candidate on a 1.5M-entry tree, 5 GB for 5 candidates). Each plan still gets its
own output files under its own `outdir` (so the per-candidate model directories stay independent, and a candidate's file
holds only its own set); the result of every plan is bin-identical to `refill()` with that plan alone. The template
histograms are read once per input and the entries/sum of weights are booked in the same loop.
`selection_test.check_candidates(model, [{workdir, cut}, ...], in_set, out_set, jobs=2)` uses it for the check stage of
`optimize_selection`: one refill pass, then the models and limits of up to `jobs` candidates at a time, each in its own
process with one thread (`OPENBLAS_NUM_THREADS=1`); `jobs` is capped at 8 (keep it small: the machine rules of the
repository allow 20 cores in total). The result of each candidate is the one `selection_test` gives for it alone (the same
`result.json` in `<workdir>`), identical for `jobs=1` and `jobs>1`.

**Statistics of a check.** A check always uses the **full input trees**; there is no thinning option here (thinning, i.e.
`max_entries` of `optimize_selection`, is a speed device for the scan only). A limit from thinned signal differs slightly from the
full one (the efficiency of a tight cut is estimated from fewer events): for the 5 best candidates of the r0103 mumem benchmark the
expected limits are 13.20 / 13.36 / 13.20 / 13.52 / 13.52 with the full signal and 13.20 / 13.28 / 13.20 / 13.44 / 13.44 with the first
100000 signal entries (scale 28.46), i.e. up to 0.6% lower, with the same candidates and inputs.

## Python

```python
from mu2estat import refill
reports = refill.refill(files, "refilled/", [{"in_set": 75, "out_set": 175, "cut": "trk_t0 > 700"}],
                        base_dir=hist_dir,            # base_dir keeps the relative layout of the files
                        keep="minimal", keep_sets=["trk_10"])   # default keep="all": full copy
refill.compare_sets(files[0], 75, reports[0]["output"], 175)      # bin-by-bin comparison of the shared histograms
```

Several cuts in one pass: `refill.refill_multi` ([below](#several-cuts-in-one-pass)).

## Task `selection_test`

`model` is a config-builder JSON config (the one that built the reference model), not a model directory. The task re-fills
the sample files of the config into `<workdir>/hists` for the given specs, writes `<workdir>/config_refilled.json` (every
histogram path `trk_<in_set>/...` becomes `trk_<out_set>/...`, the sample files and `hist_dir` point at the re-filled
files; paths of other sets, e.g. the DIO tail `trk_10/MC_GenE`, stay as they are), builds the model into
`<workdir>/model` and runs `limits` into `<workdir>/limits`.

```
python -m mu2estat run selection_test --model cfg.json --out work \
    --param in_set=75 --param out_set=175 --param 'cut=trk_t0 > 700 && trk_qual > 0.8' --param overrides='plots=0'
# several sets (e.g. the CRV-tagged set the cosmic estimate also reads): a JSON list
    --param 'refill=[{"in_set":75,"out_set":175,"cut":"trk_qual > 0.8"},{"in_set":1075,"out_set":1175,"cut":"trk_qual > 0.8"}]'
```

The same parameters go through the MCP `run_task` tool (`task=selection_test`) and the Mu2eBO kit; the limit options are
those of `limits` (`cl`, `data`, `mask_channels`, `extra_args`, ...); `keep` (`minimal`, default, or `all`) and `keep_sets` (extra
directories to keep, e.g. `trk_12,evt_75`) select the contents of the re-filled files (see [Keep modes](#keep-modes)). `overrides` are config-builder overrides
(`key=value key=value`; `hist_dir` selects the directory of the original files). The result metadata has the limits
(`limit_exp_0`, ...), and per sample and out_set `entries_in_/entries_out_/sumw_in_/sumw_out_/n_in_/n_out_/eff_<sample>_<out_set>`
(tree entries, sum of weights, normalized events before and after the cut, efficiency) and `yield_<channel>_<process>`
(expected events in the channel window of the new model), the per-file refill reports and `warnings`. Processes the cuts leave empty are dropped from the model (`dropped_processes`, also in `warnings`;
`narrowed_fit_ranges` for fits narrowed to the window); `overrides=empty_process=error` fails instead (config_builder.md, "Empty processes").

## Limitations

* **No `sys_<set>` variations**: the tree is nominal only. A config whose processes read variations of a re-filled set is
  refused; `copy_variations=true` copies the original set's variation histograms (a warning in the result) so they are not
  consistent with the cut.
* `t0err` is re-filled from `trk_t0err` (time uncertainty at the tracker middle) only when that reproduces the input set's
  histogram over the whole tree; files from Mu2eEvtAna versions that filled it at the tracker front keep it out of the
  re-filled set (reported in `not_refilled` and the warnings).
* Histograms without a tree branch (and a few that are only approximately derivable, e.g. `pExit`) are not
  re-filled, among them `MC_GenE` and the other generator-truth histograms, the momentum at other positions, and the CRV
  and upstream-track histograms. The DIO tail of a model reads `trk_10/MC_GenE` and `dP` from a set that is not re-filled,
  which is unchanged by the cut (the tail's shape; its rate comes from the cut set).
* Samples must list `files` (samples fed by the step inputs, `"input"`, are not supported), and channels with data from a
  file are not supported.
* The tree stores floats; the re-filled histograms are bin-identical to the Mu2eEvtAna ones for cut `1` (checked on the
  real Mu2eEvtAna files of signal, DIO, cosmic and RMC samples, 46 histograms per set, and identical to the old make_selection_hists.C for a quality cut).

## Re-fillable histograms

`trk_<set>/<hist>` is filled with the value of the expression of tree branches; the weight is the tree `weight`.

| histogram | expression | condition |
|---|---|---|
| `p` | `trk_p` |  |
| `p_2` | `trk_p` |  |
| `p_wide` | `trk_p` |  |
| `obs` | `trk_p` |  |
| `pExit_diff` | `trk_pexit_diff` |  |
| `t0` | `trk_t0` |  |
| `d0` | `trk_d0` |  |
| `dP` | `trk_mc_dp` |  |
| `fitCons` | `trk_fitcon` |  |
| `fitCons_log` | `log10(max(1.e-10f, trk_fitcon))` |  |
| `fitMomErr` | `trk_momerr` |  |
| `tanDip` | `trk_tandip` |  |
| `tanDip_wide` | `trk_tandip` |  |
| `cosTheta` | `trk_cos` |  |
| `rMax` | `trk_rmax` |  |
| `nActive` | `trk_nactive` |  |
| `trkQual` | `trk_qual` |  |
| `trkQual_1` | `trk_altqual` |  |
| `pid` | `trk_pid` |  |
| `pid_1` | `trk_altpid` |  |
| `trkpid` | `trk_trkonlypid` |  |
| `cosmic_id` | `trk_cosmicid` |  |
| `clusterE` | `trk_cluster` |  |
| `dt` | `trk_dt` |  |
| `ep` | `trk_ep` |  |
| `tzslope` | `trk_tzslope` |  |
| `tzslopesig` | `trk_tzslope_sig` |  |
| `ttslope` | `trk_ttslope` |  |
| `tzsloperatio` | `trk_tzslope_ratio` |  |
| `st_boundary` | `trk_stboundary` |  |
| `st_inters` | `trk_nst_up + trk_nst_down` |  |
| `ipa_inters` | `trk_nipa` |  |
| `opa_inters` | `trk_opa` |  |
| `tsda_r` | `trk_tsda_r` |  |
| `tsda_p` | `trk_tsda_p` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `tsda_pt` | `trk_tsda_pt` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `tsda_cos` | `trk_tsda_cos` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `tsda_pr` | `trk_tsda_pr` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `tsda_dt` | `trk_tsda_dt` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `tsda_dp` | `trk_tsda_dp` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `tsda_inbounds` | `trk_tsda_inbounds` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `tsda_r_vs_cos` | `trk_tsda_cos, trk_tsda_r` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `tsda_r_vs_pr` | `trk_tsda_pr, trk_tsda_r` | `trk_tsda_dt > -9999.f` (tracks with a TSDA segment) |
| `MC_PDG_0` | `trk_mc_pdg` |  |
| `MC_PDG_1` | `fabs(trk_mc_pdg)` |  |
| `MC_PSig` | `(trk_momerr > 0.) ? trk_mc_dp / trk_momerr : -999.` |  |
