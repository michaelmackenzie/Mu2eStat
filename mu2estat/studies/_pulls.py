"""Nuisance pull figure (ROOT, same style as mu2ecombine.plots): post-fit value and constraint of each nuisance."""

import math

MAX_NUISANCES = 60     # the figure shows the most pulled nuisances if there are more


def constrained(pulls):
    """{name: (pull, sigma ratio)} of the nuisances with a prefit constraint: pull = (theta - theta0) / sigma_pre and
    ratio = sigma_post / sigma_pre. Parameters without a prefit constraint (rate parameters, free shapes) are left out."""
    out = {}
    for name, p in pulls.items():
        pe = p.get("prefit_error") or 0.
        if pe > 0 and all(isinstance(p.get(k), (int, float)) and math.isfinite(p[k]) for k in ("value", "error", "prefit_value")):
            out[name] = ((p["value"] - p["prefit_value"]) / pe, p["error"] / pe)
    return out


def plot_pulls(pulls, path, label=None):
    """Left: the pull (theta - theta0)/sigma_pre of each constrained nuisance, with the post-fit uncertainty
    sigma_post/sigma_pre as its error bar (+-1 and +-2 prefit bands shaded). Right: sigma_post/sigma_pre as a horizontal
    bar (1 = not constrained by the fit). Sorted by |pull|, the largest on top. Returns the number plotted (0: no figure)."""
    import ROOT
    from mu2ecombine import plots
    rows = sorted(constrained(pulls).items(), key=lambda kv: -abs(kv[1][0]))[:MAX_NUISANCES]
    n = len(rows)
    if n == 0:
        return 0
    plots._style()
    rows = rows[::-1]
    height = int(min(2400, max(520, 28 * n + 190)))
    c = ROOT.TCanvas("c_pulls", "", 1100, height)
    keep = []
    names = [r[0] for r in rows]
    p1 = ROOT.TPad("p1", "", 0., 0., 0.62, 1.)
    p2 = ROOT.TPad("p2", "", 0.62, 0., 1., 1.)
    keep += [p1, p2]
    top, bottom = 0.07, 0.08 + 55. / height
    for pad, l, r in ((p1, 0.30 / 0.62, 0.02), (p2, 0.03, 0.05)):
        pad.SetLeftMargin(l)
        pad.SetRightMargin(r)
        pad.SetTopMargin(top)
        pad.SetBottomMargin(bottom)
        pad.SetTicks()
        pad.Draw()
    pulls_x = [x for _, (x, _) in rows]
    ratio = [s for _, (_, s) in rows]
    span = max([2.5] + [abs(x) + s + 0.3 for x, s in zip(pulls_x, ratio)])
    p1.cd()
    f1 = ROOT.TH2F("_pf1", ";(#theta #minus #theta_{0}) / #sigma_{pre};", 1, -span, span, n, 0., float(n))
    plots._axes(f1, 0.04, 0.045, 1.0, 1.0)
    f1.GetYaxis().SetNdivisions(0)
    f1.Draw("axis")
    for lo, hi, col in ((-2., 2., ROOT.kOrange - 9), (-1., 1., ROOT.kGreen - 8)):
        b = ROOT.TBox(lo, 0., hi, float(n))
        b.SetFillColor(col)
        b.Draw()
        keep.append(b)
    zero = ROOT.TLine(0., 0., 0., float(n))
    zero.SetLineStyle(2)
    zero.Draw()
    keep.append(zero)
    g = ROOT.TGraphAsymmErrors(n)
    for i, (x, s) in enumerate(zip(pulls_x, ratio)):
        g.SetPoint(i, x, i + 0.5)
        g.SetPointError(i, s, s, 0., 0.)
    g.SetMarkerStyle(20)
    g.SetLineWidth(2)
    g.Draw("P same")
    keep.append(g)
    f1.Draw("axis same")
    text = ROOT.TLatex()
    text.SetTextFont(42)
    text.SetTextAlign(32)
    text.SetTextSize(min(0.032, 0.8 / n * 0.9))
    for i, name in enumerate(names):
        text.DrawLatex(-span - 0.03 * span, i + 0.5, name)
    keep.append(text)
    p2.cd()
    xmax = max(1.2, 1.15 * max(ratio))
    f2 = ROOT.TH2F("_pf2", ";#sigma_{post} / #sigma_{pre};", 1, 0., xmax, n, 0., float(n))
    plots._axes(f2, 0.06, 0.07, 0.9, 0.9)
    f2.GetYaxis().SetNdivisions(0)
    f2.Draw("axis")
    for i, s in enumerate(ratio):
        b = ROOT.TBox(0., i + 0.15, s, i + 0.85)
        b.SetFillColor(ROOT.kAzure - 4 if s < 0.995 else ROOT.kGray + 1)
        b.Draw()
        keep.append(b)
    one = ROOT.TLine(1., 0., 1., float(n))
    one.SetLineStyle(2)
    one.Draw()
    keep.append(one)
    c.cd()
    if label:
        plots._header(p1, label, keep)
    c.SaveAs(path)
    c.Close()
    return n
