# Combine environment for Mu2eStat

Mu2eStat runs in a conda-forge environment that holds ROOT, Combine (`cms-combine`), uproot, matplotlib and scipy
together. This is separate from the muse/pyenv environments that process ntuples: **ntuple processing runs in muse or pyenv;
Combine and Mu2eStat run in the Combine environment, and the two exchange ROOT files and JSON only.** Do not source
muse, `setupmu2e` or pyenv in a shell where you activate this environment.

## Create it

Get `micromamba` (a static binary; any conda/mamba works too):

```bash
mkdir -p "$ENVS/bin" && cd "$ENVS"
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
export MAMBA_ROOT_PREFIX="$ENVS/mamba"      # package cache; keep it off your home directory
```

Either solve from the spec (newest packages that satisfy the pins):

```bash
"$ENVS/bin/micromamba" create -p "$ENVS/mu2estat" -f env/environment.yml
```

or reproduce the tested environment exactly from the lock file (linux-64 only; the packages are downloaded):

```bash
"$ENVS/bin/micromamba" create -p "$ENVS/mu2estat" --file env/linux-64.explicit.txt
```

`$ENVS` is any directory with a few GB of space (the environment is about 3.5 GB), for example under your data area.
Refresh the lock file after changing the spec with
`micromamba env export --explicit -p "$ENVS/mu2estat" > env/linux-64.explicit.txt`.

For a shared, read-only installation (a base environment plus versioned releases made with `env/make_release.sh`,
used with `source <releases>/setup_mu2estat.sh [version]`), see [PUBLISH.md](PUBLISH.md).

## Activate it

```bash
export PATH="$ENVS/mu2estat/bin:$PATH"
export PYTHONPATH="<path to Mu2eStat>:$PYTHONPATH"      # or: pip install -e <path to Mu2eStat>
python -m mu2estat env                                  # reports ok: True when Combine and ROOT are found
```

`conda activate` is not needed: with `bin` on `PATH`, ROOT finds its libraries relative to its own location and
Mu2eStat finds `libHiggsAnalysisCombinedLimit.so` next to the `combine` executable (`$CONDA_PREFIX/lib` when activated
the usual way; `COMBINE_LIBRARY` overrides).

## Why ROOT 6.36

The tested combination is ROOT 6.36.14 with cms-combine 11.1.0 (Python 3.14). On ROOT 6.38 and 6.40, the observed
AsymptoticLimits step fails with a RooFit strict-range exception; this is worth reporting to the feedstock/upstream.
The environment has its own ROOT, independent of the one in muse (which can be newer): histogram files are
version-independent, so the ROOT file is the boundary between the two worlds.

## Fallback: the container

If a conda environment is not an option, the CVMFS container
`/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cloud/combine-standalone:latest` runs the Combine commands:

```bash
export MU2ESTAT_COMBINE_BACKEND=apptainer       # default: local
export MU2ESTAT_COMBINE_IMAGE=<other image>     # optional
```

Only `combine` and `text2workspace.py` run inside it (about 10 s of startup per call); Python, ROOT (for model
building and range narrowing) and plotting still come from the calling environment, which needs uproot, matplotlib
and PyROOT.
