# Source this file to use a Mu2eStat release (Combine + mu2ecombine + mu2estat):
#
#   source <releases>/setup_mu2estat.sh            # the release that <releases>/current points at
#   source <releases>/setup_mu2estat.sh v0.3.0     # a given version ("0.3.0" works too)
#   source <releases>/setup_mu2estat.sh list       # list the installed versions
#
# Do it in a shell WITHOUT muse, setupmu2e or pyenv: the ROOT in the Combine environment cannot share a process with theirs.
# Ntuple processing (histogramming) is done in muse or pyenv; Mu2eStat takes the histogram files from there.
#
# A release (made by env/make_release.sh) holds the Python packages, docs/examples and the two Mu2eEvtAna headers; its
# ENV file names the Combine conda environment it runs in. Developers: after sourcing, put a clone first with
#   export PYTHONPATH=<Mu2eStat clone>:$PYTHONPATH
# MU2E_SYSTEMATICS_HEADER, MU2E_PHYSICS_HEADER and MU2EEVTANA_DIR already set in the shell are kept.
# No `set -e` here: this file is sourced, and a failure only prints a message and returns non-zero.

_m2s_top="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_m2s_want="${1:-current}"

if [ "$_m2s_want" = "list" ]; then
    echo "Mu2eStat releases in $_m2s_top/mu2estat:"
    for _m2s_d in "$_m2s_top"/mu2estat/v*; do [ -d "$_m2s_d" ] && echo "  $(basename "$_m2s_d")"; done
    [ -L "$_m2s_top/current" ] && echo "  current -> $(readlink "$_m2s_top/current")"
    unset _m2s_top _m2s_want _m2s_d
    return 0 2>/dev/null || exit 0
fi

case "$_m2s_want" in
    current) _m2s_rel="$_m2s_top/current" ;;
    v*) _m2s_rel="$_m2s_top/mu2estat/$_m2s_want" ;;
    *) _m2s_rel="$_m2s_top/mu2estat/v$_m2s_want" ;;
esac
_m2s_rel="$(cd "$_m2s_rel" 2>/dev/null && pwd -P)"
if [ -z "$_m2s_rel" ] || [ ! -f "$_m2s_rel/ENV" ]; then
    echo "setup_mu2estat: no release '$_m2s_want' in $_m2s_top (source it with 'list' to see the versions)" >&2
    unset _m2s_top _m2s_want _m2s_rel
    return 1 2>/dev/null || exit 1
fi
_m2s_env="$(cat "$_m2s_rel/ENV")"
if [ ! -x "$_m2s_env/bin/combine" ] || [ ! -x "$_m2s_env/bin/python" ]; then
    echo "setup_mu2estat: the Combine environment $_m2s_env of $_m2s_rel is missing" >&2
    unset _m2s_top _m2s_want _m2s_rel _m2s_env
    return 1 2>/dev/null || exit 1
fi

if [ -n "${MUSE_WORK_DIR:-}" ] || [ -n "${ROOTSYS:-}" ] || [ -n "${PYENV_VERSION:-}" ] || [ -n "${SETUP_ROOT:-}" ]; then
    echo "setup_mu2estat: WARNING: this shell has muse/ROOT/pyenv set up (MUSE_WORK_DIR, ROOTSYS, PYENV_VERSION or SETUP_ROOT)." >&2
    echo "                Its ROOT will clash with the one here. Use a fresh shell for Mu2eStat." >&2
fi

# switching releases in one shell: drop the previous release's entries
_m2s_strip() {  # _m2s_strip <path list> <entry>: the list without <entry>
    printf '%s' "$1" | tr ':' '\n' | grep -vxF "$2" | paste -sd: -
}
if [ -n "${MU2ESTAT_RELEASE:-}" ]; then
    PYTHONPATH="$(_m2s_strip "${PYTHONPATH:-}" "$MU2ESTAT_RELEASE/python")"
    [ -n "${MU2ESTAT_PREFIX:-}" ] && PATH="$(_m2s_strip "$PATH" "$MU2ESTAT_PREFIX/bin")"
    [ "${MU2E_SYSTEMATICS_HEADER:-}" = "$MU2ESTAT_RELEASE/mu2eevtana/inc/Systematics.hh" ] && unset MU2E_SYSTEMATICS_HEADER
    [ "${MU2E_PHYSICS_HEADER:-}" = "$MU2ESTAT_RELEASE/mu2eevtana/plotter/physics/Mu2ePhysics.C" ] && unset MU2E_PHYSICS_HEADER
fi

export MU2ESTAT_RELEASE="$_m2s_rel"
export MU2ESTAT_PREFIX="$_m2s_env"
export PATH="$MU2ESTAT_PREFIX/bin:$PATH"
export PYTHONPATH="$MU2ESTAT_RELEASE/python${PYTHONPATH:+:$PYTHONPATH}"
export MU2ESTAT_SHARE="$MU2ESTAT_RELEASE/share/mu2estat"
if [ -z "${MU2EEVTANA_DIR:-}" ]; then
    export MU2E_SYSTEMATICS_HEADER="${MU2E_SYSTEMATICS_HEADER:-$MU2ESTAT_RELEASE/mu2eevtana/inc/Systematics.hh}"
    export MU2E_PHYSICS_HEADER="${MU2E_PHYSICS_HEADER:-$MU2ESTAT_RELEASE/mu2eevtana/plotter/physics/Mu2ePhysics.C}"
fi
# one thread per Combine process unless the user chose otherwise (shared nodes)
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# outputs of the MCP server and tasks go to the user's own area, never into the release
[ -z "${MU2ESTAT_WORK_ROOT:-}" ] && [ -n "${USER:-}" ] && [ -d "/exp/mu2e/data/users/$USER" ] \
    && export MU2ESTAT_WORK_ROOT="/exp/mu2e/data/users/$USER/mu2estat_work"

echo "Mu2eStat release: $MU2ESTAT_RELEASE"
sed -n 's/^/  /p' "$MU2ESTAT_RELEASE/MANIFEST.txt" 2>/dev/null | grep -E "mu2estat:|env (cms-combine|root_base)"
echo "  environment: $MU2ESTAT_PREFIX"
echo "  examples and docs: $MU2ESTAT_SHARE   (start with docs/workflow.md)"
echo "  check: python -m mu2estat env     tasks: python -m mu2estat list"
unset _m2s_top _m2s_want _m2s_rel _m2s_env
unset -f _m2s_strip
