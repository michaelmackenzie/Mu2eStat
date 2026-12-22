"""Generic Combine studies on a model directory or card. Each study returns the result contract
`{status, files, message, metadata}` (see `_common.result`) and writes `result.json` in its work directory."""

from .bias_test import bias_test
from .compare_models import compare_models
from .envelope_scan import envelope_scan
from .fit_diagnostics import fit_diagnostics
from .fit_range_scan import fit_range_scan
from .limits import limits
from .livetime_scan import livetime_scan
from .nuisance_comparison import nuisance_comparison
from .optimize_selection import optimize_selection
from .parameter_scan import parameter_scan
from .selection_test import selection_test
from .significance import significance

__all__ = ["limits", "significance", "livetime_scan", "fit_range_scan", "bias_test", "envelope_scan",
           "nuisance_comparison", "fit_diagnostics", "compare_models", "parameter_scan", "selection_test",
           "optimize_selection"]
