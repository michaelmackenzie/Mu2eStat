#!/usr/bin/env bash
# Build a versioned Mu2eStat code release on top of an existing (base) Combine environment. See env/PUBLISH.md.
#
#   env/make_release.sh [--dry-run] --ref REF --env PREFIX [--evtana CLONE] [--evtana-ref REF] [--current] RELEASES
#
#   RELEASES      top directory of the releases (required); the release goes to RELEASES/mu2estat/v<version>
#   --ref REF     tag or commit of this repository to release (required; the version comes from mu2estat/__init__.py there)
#   --env PREFIX  the Combine conda environment the release runs in (bin/python, bin/combine); written to the release
#   --evtana DIR  Mu2eEvtAna clone the two headers are taken from (default: the Mu2eEvtAna next to this repository)
#   --evtana-ref  commit of that clone (default: its HEAD); the committed files are used, not the working tree
#   --current     point RELEASES/current at this release (what `source RELEASES/setup_mu2estat.sh` picks by default)
#   --dry-run     check the inputs and print what would be done (nothing is written)
#
# A release is small (a few MB): the mu2estat and mu2ecombine packages (pip --target, no dependencies), docs and
# examples, Systematics.hh and Mu2ePhysics.C from Mu2eEvtAna, a MANIFEST.txt and an ENV file naming the environment.
# It is made read-only for group and others (chmod -R a+rX,go-w). An existing release is never overwritten.
# No set -e: failures print a message and exit non-zero.

usage() { sed -n '2,19p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

DRY=0; REF=""; ENVP=""; EVTANA=""; EVTREF=""; CURRENT=0; RELEASES=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY=1 ;;
        --ref) REF="${2:?--ref needs a value}"; shift ;;
        --env) ENVP="${2:?--env needs a value}"; shift ;;
        --evtana) EVTANA="${2:?--evtana needs a value}"; shift ;;
        --evtana-ref) EVTREF="${2:?--evtana-ref needs a value}"; shift ;;
        --current) CURRENT=1 ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
        *) if [ -n "$RELEASES" ]; then echo "only one RELEASES directory allowed" >&2; exit 2; fi; RELEASES="$1" ;;
    esac
    shift
done
die() { echo "error: $*" >&2; exit 2; }
[ -n "$RELEASES" ] || { usage >&2; die "RELEASES is required"; }
[ -n "$REF" ] || die "--ref is required (tag the release first)"
[ -n "$ENVP" ] || die "--env is required"
case "$RELEASES" in /*) ;; *) RELEASES="$PWD/$RELEASES" ;; esac
ENVP="$(cd "$ENVP" 2>/dev/null && pwd -P)" || die "--env: no such directory"
[ -x "$ENVP/bin/python" ] && [ -x "$ENVP/bin/combine" ] || die "$ENVP has no bin/python or bin/combine"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHA="$(git -C "$REPO" rev-parse --verify "$REF^{commit}" 2>/dev/null)" || die "unknown ref $REF in $REPO"
VERSION="$(git -C "$REPO" show "$SHA:mu2estat/__init__.py" | sed -n 's/^__version__ *= *"\([^"]*\)".*/\1/p')"
[ -n "$VERSION" ] || die "no __version__ in mu2estat/__init__.py at $REF"
EVTANA="${EVTANA:-$REPO/../Mu2eEvtAna}"
EVTANA="$(cd "$EVTANA" 2>/dev/null && pwd)" || die "Mu2eEvtAna clone not found (--evtana)"
EVTSHA="$(git -C "$EVTANA" rev-parse --verify "${EVTREF:-HEAD}^{commit}" 2>/dev/null)" || die "unknown Mu2eEvtAna ref ${EVTREF:-HEAD}"
SYS_SRC="inc/Systematics.hh"; PHYS_SRC="plotter/physics/Mu2ePhysics.C"
for f in "$SYS_SRC" "$PHYS_SRC"; do
    git -C "$EVTANA" cat-file -e "$EVTSHA:$f" 2>/dev/null || die "$f not in Mu2eEvtAna $EVTSHA"
done
REL="$RELEASES/mu2estat/v$VERSION"
[ -e "$REL" ] && die "$REL exists: releases are never overwritten (bump the version)"

echo "release:   $REL"
echo "mu2estat:  $VERSION from $REF ($SHA)"
echo "env:       $ENVP"
echo "headers:   Mu2eEvtAna $EVTSHA ($EVTANA)"
if ls -d "$ENVP"/lib/python3*/site-packages/*mu2estat* >/dev/null 2>&1; then
    echo "warning: the environment itself has mu2estat installed; the release's copy comes first on PYTHONPATH" >&2
fi
[ "$DRY" = 1 ] && { echo "(dry run: nothing written)"; exit 0; }

fail() { echo "FAILED: $*" >&2; [ -n "${TMPSRC:-}" ] && rm -rf "$TMPSRC"; rm -rf "$REL"; exit 1; }
TMPSRC="$(mktemp -d "${TMPDIR:-/tmp}/mu2estat_release.XXXXXX")" || exit 1
git -C "$REPO" archive "$SHA" | tar -x -C "$TMPSRC" || fail "git archive $SHA"
mkdir -p "$REL" "$REL/share/mu2estat" "$REL/mu2eevtana/inc" "$REL/mu2eevtana/plotter/physics" || fail "mkdir $REL"

# (a) the packages, without dependencies (the environment provides them)
echo "+ pip install --no-deps --target $REL/python"
env -i HOME="$HOME" PATH="$ENVP/bin:/usr/bin:/bin" "$ENVP/bin/python" -m pip install -q --no-deps --no-warn-script-location \
    --target "$REL/python" "$TMPSRC" > "$TMPSRC.pip.log" 2>&1 || { tail -n 20 "$TMPSRC.pip.log" >&2; rm -f "$TMPSRC.pip.log"; fail "pip install"; }
rm -f "$TMPSRC.pip.log"
env -i HOME="$HOME" PATH="$ENVP/bin:/usr/bin:/bin" "$ENVP/bin/python" -m compileall -q "$REL/python" > /dev/null || fail "compileall"

# (b) docs, examples, headers
cp -r "$TMPSRC/examples" "$TMPSRC/docs" "$TMPSRC/README.md" "$REL/share/mu2estat/" || fail "copy docs"
find "$REL/share/mu2estat" -name __pycache__ -prune -exec rm -rf {} +
git -C "$EVTANA" show "$EVTSHA:$SYS_SRC" > "$REL/mu2eevtana/$SYS_SRC" || fail "Systematics.hh"
git -C "$EVTANA" show "$EVTSHA:$PHYS_SRC" > "$REL/mu2eevtana/$PHYS_SRC" || fail "Mu2ePhysics.C"
echo "$ENVP" > "$REL/ENV"
rm -rf "$TMPSRC"; TMPSRC=""

# (c) smoke test in a clean environment, exactly as the setup script sets it up
smoke() {
    echo "+ (release) $*"
    ( cd "$REL" && env -i HOME="$HOME" USER="${USER:-}" LANG=C.UTF-8 PATH="$ENVP/bin:/usr/bin:/bin" PYTHONPATH="$REL/python" \
        MU2E_SYSTEMATICS_HEADER="$REL/mu2eevtana/$SYS_SRC" MU2E_PHYSICS_HEADER="$REL/mu2eevtana/$PHYS_SRC" \
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$@" > /dev/null ) || fail "smoke test: $*"
}
smoke python -c "import os, mu2estat, mu2ecombine; assert mu2estat.__file__.startswith('$REL/'), mu2estat.__file__; assert mu2estat.__version__ == '$VERSION'"
smoke python -c "from mu2ecombine import inputs, physics; assert inputs.mu2eevtana_systematics(); physics._root_namespace()"
smoke python -m mu2estat list
smoke python -m mu2estat env

# (d) manifest, permissions, setup script, current link
{
    echo "created:        $(date -u +%Y-%m-%dT%H:%M:%SZ) by ${USER:-unknown}"
    echo "mu2estat:       $VERSION"
    echo "mu2estat git:   $SHA (ref $REF)"
    echo "mu2eevtana git: $EVTSHA (Systematics.hh, Mu2ePhysics.C)"
    echo "environment:    $ENVP"
    [ -f "$ENVP/MANIFEST.txt" ] && sed -n 's/^\(cms-combine\|root_base\|python\):/  env \1:/p' "$ENVP/MANIFEST.txt"
} > "$REL/MANIFEST.txt"
chmod -R a+rX,go-w "$REL" || fail "chmod"
# the top-level setup script comes from this checkout (it handles every release); it is replaced by each new release
cp "$REPO/env/setup_release.sh" "$RELEASES/setup_mu2estat.sh" || fail "setup script"
chmod a+r,go-w "$RELEASES/setup_mu2estat.sh" "$RELEASES" "$RELEASES/mu2estat"
if [ "$CURRENT" = 1 ]; then
    ln -sfn "mu2estat/v$VERSION" "$RELEASES/current" || fail "current link"
    echo "current -> mu2estat/v$VERSION"
fi
cat <<MSG

Release ready: $REL   (manifest: $REL/MANIFEST.txt)
Users:  source $RELEASES/setup_mu2estat.sh [v$VERSION]     (in a shell without muse, setupmu2e or pyenv)
MSG
