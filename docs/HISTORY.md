# History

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
