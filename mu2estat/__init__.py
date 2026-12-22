"""Mu2eStat: the statistics layer for Mu2e Combine analyses.

Models are built with `mu2ecombine` (ROOT histograms and RooFit PDFs in, Combine datacards out). `mu2estat` runs Combine
on them and wraps the usual studies (limits, significance, scans, bias tests) as tasks with one result contract:
`{status, files, message, metadata}`. Run `python -m mu2estat list`.
"""

__version__ = "0.3.0"
