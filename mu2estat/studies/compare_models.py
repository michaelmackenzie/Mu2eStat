"""Compare two written models: cards, rates, fits, shapes bin by bin and workspace parameters (mu2estat.compare)."""

import os

from .. import runner
from ._common import StudyError, result, study


@study
def compare_models(model, workdir, other="", rel_tol=1e-6, abs_tol=1e-12, max_listed=8):
    """Compare `model` (A) with the model directory `other` (B): card lines (comment lines and line order reported
    separately), the rate and kind of every process, the fits (function, status, range, chi2, parameters), every
    histogram of shapes/<channel>.root bin by bin, and the workspaces (variables, data sets, PDFs). Two numbers agree
    if |b - a| <= abs_tol + rel_tol * max(|a|, |b|). The full report is written to compare.json."""
    from ..compare import compare_models as compare

    if not other:
        raise StudyError("give the second model: parameter other=<model directory>")
    try:
        rep = compare(model, other, rel_tol=rel_tol, abs_tol=abs_tol, max_listed=int(max_listed))
    except ValueError as e:
        raise StudyError(str(e)) from None
    path = os.path.join(workdir, "compare.json")
    runner.write_json(path, rep)
    meta = dict(identical=1.0 if rep["identical"] else 0.0, a=rep["a"], b=rep["b"], verdict=rep["verdict"],
                n_card_files_differing=rep["cards"]["n_files_differing"],
                n_card_files_reordered=sum(f["status"] == "reordered" for f in rep["cards"]["files"].values()),
                n_rate_diffs=rep["rates"]["n_diff"], max_rate_rel_diff=rep["rates"].get("max_rel_diff", 0.),
                n_fit_diffs=rep["rates"].get("n_fit_diff", 0),
                n_shape_diffs=rep["shapes"]["n_diff"], max_shape_rel_diff=rep["shapes"]["max_rel_diff"],
                n_param_diffs=rep["workspace"]["n_param_diff"], max_param_rel_diff=rep["workspace"]["max_param_rel_diff"],
                max_dataset_rel_diff=rep["workspace"]["max_dataset_rel_diff"], max_pdf_rel_diff=rep["workspace"]["max_pdf_rel_diff"])
    return result("success", rep["verdict"], files=[path], **meta)
