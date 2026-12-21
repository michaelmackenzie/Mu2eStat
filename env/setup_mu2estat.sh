# Source this file to use Mu2eStat (Combine + mu2ecombine + mu2estat):   source <release>/setup_mu2estat.sh
#
# Do it in a shell WITHOUT muse, setupmu2e or pyenv: the ROOT in this environment cannot share a process with theirs.
# Ntuple processing (histogramming) is done in muse or pyenv; this environment takes the histogram files from there.
#
# The environment prefix is, in order: $MU2ESTAT_PREFIX, the directory of this file (a release made by env/make_env.sh
# has this file at its top), or the `conda` directory next to it. No `conda activate` is needed.
# No `set -e` here: this file is sourced, and a failure only prints a message and returns non-zero.

_mu2estat_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_mu2estat_prefix=""
for _c in "${MU2ESTAT_PREFIX:-}" "$_mu2estat_here" "$_mu2estat_here/conda"; do
    if [ -n "$_c" ] && [ -x "$_c/bin/combine" ] && [ -x "$_c/bin/python" ]; then _mu2estat_prefix="$_c"; break; fi
done
if [ -z "$_mu2estat_prefix" ]; then
    echo "setup_mu2estat: no Combine environment found (set MU2ESTAT_PREFIX; see env/README.md to create one)" >&2
    unset _mu2estat_here _mu2estat_prefix _c
    return 1 2>/dev/null || exit 1
fi

if [ -n "${MUSE_WORK_DIR:-}" ] || [ -n "${ROOTSYS:-}" ] || [ -n "${PYENV_VERSION:-}" ] || [ -n "${SETUP_ROOT:-}" ]; then
    echo "setup_mu2estat: WARNING: this shell has muse/ROOT/pyenv set up (MUSE_WORK_DIR, ROOTSYS, PYENV_VERSION or SETUP_ROOT)." >&2
    echo "                Its ROOT will clash with the one here. Use a fresh shell for Mu2eStat." >&2
fi

export MU2ESTAT_PREFIX="$_mu2estat_prefix"
export PATH="$MU2ESTAT_PREFIX/bin:$PATH"
# one thread per Combine process unless the user chose otherwise (shared nodes)
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# examples and docs shipped with the release (absent in a bare environment)
[ -d "$MU2ESTAT_PREFIX/share/mu2estat" ] && export MU2ESTAT_SHARE="$MU2ESTAT_PREFIX/share/mu2estat"

echo "Mu2eStat environment: $MU2ESTAT_PREFIX"
[ -f "$MU2ESTAT_PREFIX/MANIFEST.txt" ] && sed -n 's/^\(mu2estat:\|cms-combine:\|root_base:\)/  \1/p' "$MU2ESTAT_PREFIX/MANIFEST.txt"
[ -n "${MU2ESTAT_SHARE:-}" ] && echo "  examples and docs: $MU2ESTAT_SHARE   (start with docs/workflow.md)"
echo "  check: python -m mu2estat env     tasks: python -m mu2estat list"
unset _mu2estat_here _mu2estat_prefix _c
