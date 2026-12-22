#!/usr/bin/env bash
# Build the Combine + Mu2eStat conda environment into a prefix. See env/PUBLISH.md.
#
#   env/make_env.sh [--dry-run] [--lock] [--base | --ref TAG_OR_COMMIT] [--micromamba PATH] [--cache DIR] PREFIX
#
#   PREFIX        where to create the environment (required; there is no default). About 3.5 GB.
#   --dry-run     print the commands without running them (nothing is created)
#   --lock        create from env/linux-64.explicit.txt (the tested 311 packages) instead of solving env/environment.yml
#   --ref REF     install Mu2eStat from this tag/commit of this repository (default: the current checkout, as it is)
#   --base        base environment only: no Mu2eStat inside (use env/make_release.sh for versioned code releases on top)
#   --micromamba  micromamba executable (default: the one on PATH)
#   --cache DIR   package cache (MAMBA_ROOT_PREFIX; default: <PREFIX>.pkgs, removed at the end)
# No set -e before the checks below: failures are reported with a message and a non-zero exit.

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

DRY=0; LOCK=0; BASE=0; REF=""; MM="micromamba"; CACHE=""; PREFIX=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --lock) LOCK=1 ;;
        --base) BASE=1 ;;
        --ref) REF="${2:?--ref needs a value}"; shift ;;
        --micromamba) MM="${2:?--micromamba needs a value}"; shift ;;
        --cache) CACHE="${2:?--cache needs a value}"; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
        *) if [ -n "$PREFIX" ]; then echo "only one PREFIX allowed" >&2; exit 2; fi; PREFIX="$1" ;;
    esac
    shift
done
if [ -z "$PREFIX" ]; then echo "error: PREFIX is required" >&2; usage >&2; exit 2; fi
case "$PREFIX" in /*) ;; *) PREFIX="$PWD/$PREFIX" ;; esac
if [ -e "$PREFIX" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ]; then
    echo "error: $PREFIX exists and is not empty" >&2; exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SPEC="$REPO/env/environment.yml"
LOCKFILE="$REPO/env/linux-64.explicit.txt"
CACHE="${CACHE:-$PREFIX.pkgs}"
if [ "$DRY" = 0 ]; then
    command -v "$MM" >/dev/null 2>&1 || [ -x "$MM" ] || { echo "error: micromamba not found (see env/README.md, or --micromamba PATH)" >&2; exit 2; }
    [ -f "$SPEC" ] && [ -f "$LOCKFILE" ] || { echo "error: env/environment.yml or the lock file is missing in $REPO" >&2; exit 2; }
fi

run() {
    echo "+ $*"
    if [ "$DRY" = 0 ]; then "$@" || { echo "FAILED: $*" >&2; exit 1; }; fi
}

export MAMBA_ROOT_PREFIX="$CACHE"

# (a) environment
if [ "$LOCK" = 1 ]; then
    run "$MM" create -y -p "$PREFIX" --file "$LOCKFILE"
else
    run "$MM" create -y -p "$PREFIX" -f "$SPEC"
fi

# (b) Mu2eStat, non-editable, no dependencies from pip (conda provides them)
if [ "$BASE" = 1 ]; then
    SHA=""; echo "+ (base environment: Mu2eStat not installed)"
elif [ -n "$REF" ]; then
    SHA="$(git -C "$REPO" rev-parse --verify "$REF^{commit}" 2>/dev/null)"
    if [ -z "$SHA" ] && [ "$DRY" = 0 ]; then echo "error: unknown ref $REF in $REPO" >&2; exit 2; fi
    run "$PREFIX/bin/python" -m pip install --no-deps "git+file://$REPO@${SHA:-$REF}"
else
    SHA="$(git -C "$REPO" rev-parse HEAD 2>/dev/null)"
    [ -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" ] && SHA="$SHA+local-changes"
    run "$PREFIX/bin/python" -m pip install --no-deps "$REPO"
fi

# (c) smoke test, with the environment on PATH only (no activation)
smoke() {
    echo "+ (PATH=$PREFIX/bin:\$PATH) $*"
    if [ "$DRY" = 0 ]; then
        ( cd "$PREFIX" && PATH="$PREFIX/bin:$PATH" "$@" > /dev/null ) || { echo "SMOKE TEST FAILED: $*" >&2; exit 1; }
    fi
}
smoke combine --help
if [ "$BASE" = 1 ]; then
    smoke python -c "import ROOT, uproot, numpy, scipy, matplotlib, fastmcp"
else
    smoke python -c "import mu2ecombine, mu2estat, ROOT, uproot"
    smoke python -m mu2estat list
    smoke python -m mu2estat env
fi

# (c2) files for users: the setup script at the top of the prefix, examples and docs under share/mu2estat
echo "+ install setup_mu2estat.sh, examples/, docs/, README.md into $PREFIX"
if [ "$DRY" = 0 ] && [ "$BASE" = 0 ]; then
    SRC="$REPO"
    if [ -n "$REF" ]; then   # ship the files of the tagged version, not of the working tree
        SRC="$(mktemp -d)"; git -C "$REPO" archive "$SHA" | tar -x -C "$SRC" || { echo "FAILED: git archive $SHA" >&2; exit 1; }
    fi
    mkdir -p "$PREFIX/share/mu2estat" || exit 1
    cp "$SRC/env/setup_mu2estat.sh" "$PREFIX/setup_mu2estat.sh" || exit 1
    cp -r "$SRC/examples" "$SRC/docs" "$SRC/README.md" "$PREFIX/share/mu2estat/" || exit 1
    find "$PREFIX/share/mu2estat" -name __pycache__ -prune -exec rm -rf {} +
    [ "$SRC" != "$REPO" ] && rm -rf "$SRC"
fi

# (d) manifest
echo "+ write $PREFIX/MANIFEST.txt"
if [ "$DRY" = 0 ]; then
    pkgver() { ls "$PREFIX/conda-meta" | sed -n "s/^$1-\([0-9][^-]*\)-.*\.json$/\1/p" | head -n 1; }
    {
        echo "created:        $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "cms-combine:    $(pkgver cms-combine)"
        echo "root_base:      $(pkgver root_base)"
        echo "python:         $("$PREFIX/bin/python" -c 'import platform; print(platform.python_version())')"
        if [ "$BASE" = 1 ]; then echo "mu2estat:       none (base environment; releases from env/make_release.sh)"; else
        echo "mu2estat:       $("$PREFIX/bin/python" -c 'import mu2estat; print(mu2estat.__version__)')"
        echo "mu2estat git:   ${SHA:-unknown}${REF:+ (ref $REF)}"; fi
        echo "built from:     $([ "$LOCK" = 1 ] && echo "env/linux-64.explicit.txt (explicit lock)" || echo "env/environment.yml (solved)")"
        echo "packages:       $(ls "$PREFIX/conda-meta"/*.json | wc -l)"
    } > "$PREFIX/MANIFEST.txt"
    rm -rf "$CACHE"
fi

# (e) read-only publication steps (printed, not run)
cat <<MSG

Environment ready: $PREFIX   (manifest: $PREFIX/MANIFEST.txt)
To publish it read-only in a shared area, as the owner:
  "$PREFIX/bin/python" -m compileall -q "$PREFIX/lib" > /dev/null     # write the .pyc files now, not at first use
  chmod -R a+rX,go-w "$PREFIX"            # everyone can read and run; nobody but the owner can write
  chmod -R a-w "$PREFIX"                  # optional: also remove the owner's write bit (needs chmod -R u+w to update)
  ls -ld "$PREFIX" "$PREFIX/bin/combine"  # check; test as another user: PATH=$PREFIX/bin:\$PATH python -m mu2estat env
Users then do:  source $PREFIX/setup_mu2estat.sh     (PATH only, no conda activate; with --base: make a release first)
MSG
