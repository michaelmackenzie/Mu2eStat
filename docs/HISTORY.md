# History

- **2026-12-22**: version 0.4.0. Tree refill and `selection_test` with minimal-copy, batched and parallel checks; cut optimizer
  `optimize_selection` with a fixed preselection (default: the legacy optimize_selection_fast.C cuts, `flavour`), conditions on
  window/veto cuts, weight-preserving thinning (`max_entries`), legacy-style outputs (ROC PNGs, cut validation, tree cross-check,
  text summaries) and a fast check stage (full statistics, bounded memory); config_builder `empty_process` (drop | error, fit
  ranges narrowed to the window when only the window has entries); mumep_ana statistics methods (entry below; bias_test
  `skip_bad_fits` default 0). Needs Mu2eEvtAna a56f3b9 or later for the `trk_dt` alias.

- **2026-12-22**: mumep_ana generic pieces ported (status item 9): tasks `cut_and_count`, `hybrid_limits` (and `significance --param
  method=hybridnew`), `bias_scan`, the `plot_combine_fits.C` statistics and figure in `bias_test`, and POI selection
  (`poi`, `other_pois`, `all_pois`) in the limit, significance and bias studies. Models with several POIs: the other POIs were
  floating at 1 before and are now set to 0 and frozen by default. docs/stat_methods.md.

- **2026-12-22**: version 0.3.0. Shared installations as a base Combine environment plus versioned code releases:
  `env/make_release.sh` (pip --target release with docs, examples, the two Mu2eEvtAna headers, ENV and MANIFEST; smoke test;
  read-only), `env/setup_release.sh` (installed as `<releases>/setup_mu2estat.sh`; `source ... [vX.Y.Z|list]`),
  `env/make_env.sh --base` (environment without Mu2eStat inside). PUBLISH.md describes the layout and how to convert an
  existing environment. No change to the packages.

- **2026-12-21**: config-builder samples can take their files from a workflow step: `"input": "<pattern>"` instead of
  `files`, matched on the file basename (`config_builder.resolve_inputs`, shared by the builder and the kit `check`); the
  input files arrive in the kit's `input_param` (default `hist_files`; config/override key `inputs_param`), unmatched samples,
  ambiguous files and unused inputs are errors (`allow_unused_inputs` relaxes the last). `describe_config` shows
  `from input <pattern>`. MCP `build_model` / `run_task` accept a dotted module name as builder (as the CLI and the kit),
  with the dotted override keys in their params. Configs with `files` are unchanged.

- **2026-12-21**: knob discovery and config validation: `config_builder.describe_config` / `validate_report`, CLI
  `describe-config` / `validate-config`, MCP tools `describe_config` / `validate_config`; the kit `check` validates
  `mu2estat.config_builder` requests (config and override keys) before submit, `describe(params)` returns `builder_knobs`, and
  the kit accepts a dotted module name as builder (it was turned into a file path before). Other builders unchanged.

- **2026-12-21**: `mu2estat.config_builder`: generic JSON-config model builder with flat study overrides and a
  `--validate` entry point (`docs/config_builder.md`, `examples/config_builder_example.json`, `tests/test_config_builder.py`).
  No change to existing behavior.
- **2026-12-20**: `mu2ecombine` moved here from `combine/` of github michaelmackenzie/Mu2eEvtAna
  (commit 8e411b8, "Add landau-cb function"). Package, tests and examples were copied unchanged; the design notes
  (`PLAN.md` of the Mu2eEvtAna clone) are in `mu2ecombine_design.md`. `mu2ecombine.combine.load_library` was changed to find
  the Combine library of the active installation (see below). Nothing else differs from 8e411b8.
  The user documentation is `docs/mu2ecombine.md` (was `combine/README.md`).
- Developed originally on ROOT 6.32 + a patched standalone Combine; the suite passes unchanged on ROOT 6.36.14 +
  conda-forge cms-combine 11.1.0.
