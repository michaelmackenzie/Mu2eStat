# Publishing the Combine environment

How to build the Combine + Mu2eStat environment once and share it, so that analyzers do not each create 3.5 GB of their own.
For a personal environment, [README.md](README.md) is enough.

## What is in it

| Pin | Why |
|---|---|
| `cms-combine=11.1` | Combine from conda-forge (the `combine` and `text2workspace.py` executables and `libHiggsAnalysisCombinedLimit`) |
| `root_base=6.36` | ROOT 6.36.x. With cms-combine 11.x on ROOT 6.38 and 6.40 the observed `AsymptoticLimits` step throws a RooFit strict-range exception ("Value X is outside the default range [0,Y] of r"); 6.36 passes every Mu2eStat test, including autoMCStats. See the header of [environment.yml](environment.yml). Relax the pin only after re-running the tests on the newer ROOT. |
| `python>=3.12`, `numpy`, `scipy`, `uproot`, `matplotlib-base`, `fastmcp` | analysis and MCP-server dependencies; unpinned in the spec, fixed by the lock file |
| `mu2estat` (pip, from this repository) | installed non-editable by `make_env.sh`; it also provides `mu2ecombine` |

The prefix is about **3.5 GB** and, from the lock file, **311 packages** (`conda-meta` also lists the pip-installed `mu2estat`).

## Lock file

`env/linux-64.explicit.txt` is the explicit lock file (`micromamba env export --explicit`, 311 package URLs, linux-64 only).
A copy with the same content was kept outside the repository as `combine_r636.explicit.txt`; the repository already has it
under the name above, so that name stays (the README commands refer to it). Create or refresh it after any change of the spec:

```bash
micromamba env export --explicit -p <prefix> > env/linux-64.explicit.txt
```

Publish from the lock file (`make_env.sh --lock`) so that everyone gets exactly the tested packages; solve from
`environment.yml` (the default of `make_env.sh`) only to test newer versions, then re-run the tests and refresh the lock file.

## Build it

```bash
env/make_env.sh --dry-run --lock /some/shared/path/mu2estat-r636     # print the steps
env/make_env.sh --lock [--ref TAG_OR_COMMIT] [--micromamba PATH] /some/shared/path/mu2estat-r636
```

The prefix is required (no default). The script creates the environment with micromamba, pip-installs this repository
(non-editable, `--no-deps`; from `--ref` if given, else the current checkout), runs a smoke test (`combine --help`,
`import mu2ecombine, mu2estat, ROOT, uproot`, `python -m mu2estat list` and `env`), writes `<prefix>/MANIFEST.txt`
(cms-combine, root_base, python and mu2estat versions, git SHA) and prints the commands that make the prefix read-only.
Tag a release in the repository first and build from that tag, so the manifest identifies the code.

## Use it

Activation is by `PATH` only; `conda activate` is not needed:

```bash
export PATH=<prefix>/bin:$PATH
python -m mu2estat env        # ok: True when Combine and ROOT are found
```

**Rule: ntuple processing runs in muse or pyenv; Combine and Mu2eStat run in this environment. They exchange only ROOT
files (histograms) and JSON.** Never source muse, `setupmu2e` or pyenv in a shell that uses this environment: ROOT in
muse/pyenv and ROOT here cannot share a process.

## Where to put it

1. **Shared read-only prefix on `/exp` (first choice).** Build it as one owner, make it read-only (`make_env.sh` prints
   the commands: `compileall`, then `chmod -R a+rX,go-w`), and give the path to analyzers. Updates are a new prefix
   (name it with the Combine and ROOT versions, e.g. `...-r636-v2`) and a changed `PATH`; keep the old one until users have moved.
2. **A CVMFS request.** Conda prefixes embed absolute paths (the prefix is written into scripts and binaries when the
   packages are installed). A prefix built under `/exp/...` and copied to CVMFS therefore does not work. Either build it
   in place at the final CVMFS path at build time, or relocate it with `conda-pack` (`conda-pack -p <prefix>`, then
   `conda-unpack` after unpacking at the new location). The relocation route is **untested** here; test it, including
   ROOT and `combine`, before asking for a CVMFS location.
3. **Container fallback**, when no conda environment is possible:
   `/cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-cloud/combine-standalone:latest`
   (`MU2ESTAT_COMBINE_BACKEND=apptainer`, see [README.md](README.md)). It runs `combine` and `text2workspace.py` only: it has
   no uproot, matplotlib or fastmcp, so Python, PyROOT (model building, range narrowing) and plotting must come from the
   calling environment.
