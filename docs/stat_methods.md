# Statistical methods ported from mumep_ana

Cut-and-count limits, toy-based (HybridNew) limits and significance, the bias-study figures and models with several signal
strengths. They are tasks like the others (`python -m mu2estat run <task> --model ... --param k=v`, MCP `run_task`, statkit);
the generic code replaced the one-off scripts of mumep_ana (`selection_comparisons.py`, `bias_test.py` with
`tools/plot_combine_fits.C`).

## Cut-and-count: `cut_and_count`

A counting model has one bin per channel and only log-normal uncertainties. The task reports, for it,

| key | meaning |
|---|---|
| `limit_obs`, `limit_exp_*` | CLs upper limit with all uncertainties (Asimov by default: `limit_obs` is then the median expected) |
| `limit_exp_0_stat_only` | the same with the constrained nuisances frozen (`allConstrainedNuisances`) |
| `significance_exp`, `significance_exp_stat_only` | Asimov significance at `signal_strength` (`data=observed`: `significance_obs`) |
| `systematic_degradation` | `limit_exp_0 / limit_exp_0_stat_only - 1` |
| `limit_exp_0_shape[_stat_only]`, `cc_to_shape_ratio` | with `compare_shape`: the shape model next to it (the table of `selection_comparisons.py`) |
| `limit_hybrid`, `limit_hybrid_err` | with `toys > 0`: the toy-based CLs limit of the counting model (see below) |
| `reference_br`, `br_exp_0` | the branching fraction of r = 1 (card header `# R_mue used for signal:`) and the limit in those units |

and writes `cut_and_count.png` (the expected limit of each variant). Inputs, one of:

- `model` = a shape model directory with a `cc/` subdirectory (the counting model of the config builder or of mu2ecombine's
  `counting_model`; `cc_dir` names the subdirectory); `compare_shape` also runs the shape model;
- `model` = a counting model directory or card;
- `yields` = a JSON object, `model` is then ignored (give any existing path; the work directory will do):
  `{"signal": 0.32, "signal_unc": 0.10, "backgrounds": {"dio": 0.05, "cosmic": {"rate": 5.0, "unc": 0.2}}, "observed": 5.1}`
  (events at r = 1; relative log-normal uncertainties, one nuisance per process; `observed` defaults to the background sum
  and is needed with `data=observed`). The card is written to `<workdir>/counting/combined.txt`.

`extra_args` apply to every run; the limit-only options `--rAbsAcc`, `--rRelAcc`, `--noFitAsimov` are dropped for the
significance. `jobs` runs the variants in parallel.

## Toy-based limits: `hybrid_limits`, and `significance --param method=hybridnew`

Combine `-M HybridNew` with the settings of mumep_ana's `legacy/cls_toys.sh`: `--LHCmode LHC-limits`, minimizer strategy 0 with
the pre-fit scan, `--clsAcc 0.005 --confidenceTolerance 0.05 --interpAcc 0.1 --rRelAcc 0.001 --rAbsAcc 0.01`, Asimov data
(`-t -1`) by default. Parameters: `lhc_mode` (`LHC-limits`, `LHC-significance`, `LHC-freq`) or `test_statistic`
(`LEP`, `TEV`, `LHC`, `Profile`, replaces the mode), `cls_acc`, `cl`, `data` (`asimov` | `observed`), `seed`.

- `mode=adaptive` (default): one Combine search. `toys` is the number of toys per iteration (0: Combine's default). Result:
  `limit_obs` and `limit_obs_err`.
- `mode=grid`: `toys` toys at each of `n_points` signal strengths (or the `points` list), one process per point (`--singlePoint
  --saveHybridResult --clsAcc 0`, seeds `seed + i`), merged with `hadd` into `<workdir>/hybrid_limits_grid/grid.root` and read
  back with `--readHybridResults --grid`: the observed limit and the expected bands `limit_exp_m2 ... limit_exp_p2`
  (`--expectedFromGrid`). The default grid spans 0.6 x the -2 sigma to 1.3 x the +2 sigma asymptotic expected limit. Points
  with CLs = 0 or 1 and no error are left out of the observed limit (they spoil Combine's fit of the CLs curve); `grid_cls`
  lists the CLs of each point. A grid that does not bracket the limit gives a warning: widen it.
- Without `r_max` the range is 5 x the asymptotic median limit (the asymptotic limits are reported as `asymptotic_limit_*`).

**Cores.** `jobs` is the number of cores of the run: forked toys in adaptive mode, parallel grid points in grid mode. The MCP
server reserves `jobs` cores of `MU2ESTAT_MAX_CORES` (default 8) per run, and a Combine job is single-threaded (BLAS threads
off), so a run never uses more than `jobs`. Toy limits are slow: size `toys` and `cls_acc` to the budget (a 20-bin toy model takes
~10 s for 1000 toys).

The significance with `method=hybridnew` uses `--LHCmode LHC-significance --significance` with `toys` background-only toys
(`jobs` forked processes), for the same Asimov (`signal_strength`) or observed data, and adds `significance_err`, `pvalue_err`.

## Bias studies: `bias_test`, `bias_scan`

`bias_test` writes `bias_test.png` with the content of mumep_ana's `plot_combine_fits.C`: left, the fitted r with the central
68% and 95% of the toys, the median and the true value; right, the pull histogram (40 bins in [-4, 4]) with the N(0, 1)
reference, the binned-likelihood Gaussian fit and the text with the fit mean/width, median, mean and RMS. The numbers are in the
metadata: `pull_mean`, `pull_width` (RMS), `pull_median`, `pull_fit_mean[_err]`, `pull_fit_width[_err]`, `r_median`, `r_q16`,
`r_q84`, `r_q025`, `r_q975`, `r_mean`, `r_bias`, `r_median_bias_sigma68`, and the counts `n_toys`, `n_good` (pulls), `n_skipped`,
`n_bad_err`, `n_r_at_bound`. The selections are the macro's:

- `skip_bad_fits` 0 (default, as mumep_ana) = all fits, 1 = also drop fits whose lower and upper errors differ by more than a
  factor 2, 2 = also drop fits with a non-zero fit status;
- the pull uses the error on the side facing the true value (`err_mode`: `asymmetric`, `symmetric`, `hi`, `lo`); a toy whose
  error there is not positive/finite, or reaches the fit-range limit, stays in the r distribution but not in the pull.

`bias_scan` runs `bias_test` at each value of the comma list `injected` (`jobs` points in parallel, seed + index) and plots
(`bias_scan.png`) the pull mean (0 expected), the pull width (1 expected) and the mean fitted r minus the injected value
against the injected r. Metadata: `points` (the per-point statistics), `max_abs_pull_mean`, `max_pull_width_dev`,
`max_abs_r_bias`. The per-point outputs are in `<workdir>/points/`.

## Models with several POIs

Models written with `Model.add_poi` (multiSignalModel) have several signal strengths. The studies `limits`, `significance`,
`hybrid_limits`, `cut_and_count`, `bias_test` and `bias_scan` take

- `poi`: the one to report (default: the first POI of `model.json`), passed as `--redefineSignalPOIs`, `--rMin/--rMax` and the
  `<poi>`, `<poi>Err`, ... branches of the toy fits; for a POI other than `r` the Asimov value is set with `--setParameters`
  (`--expectSignal` only sets `r`);
- `other_pois`: `fix` (default) sets the other POIs to 0 and freezes them (each signal alone, as the model's `commands.sh`),
  `float` starts them at 0 and profiles them. Give other values with `set_parameters`;
- `limits` also takes `all_pois=1`: every POI in turn, `limits_by_poi` (one dict of limits per POI) and the flat keys
  `limit_<quantile>__<poi>`; the plain `limit_*` keys are those of `poi`.

Before this change the other POIs were left floating at their default value of 1 (they contributed signal to the Asimov
data), so results for models with several POIs differ from earlier ones. `fit_diagnostics`, `parameter_scan`, `livetime_scan`
and the others still report the first POI only.

## Validation against mumep_ana (2026-12-22)

The cut-and-count and shape limits of a mumep_ana model (`mumem_75_r0108_hists`) reproduce the stored Combine outputs exactly
(median, bands, statistics-only); `hybrid_limits` gives the same number as the mumep recipe (`cls_toys.sh` options) run directly with
the same seed; the statistics of `bias_test` reproduce `plot_combine_fits.C` on a stored 1000-toy file to the digits it prints
(pull fit mean -0.026 +- 0.033, width 1.027 +- 0.023, median/68% of r), also end to end from a fresh run with the same seed.
