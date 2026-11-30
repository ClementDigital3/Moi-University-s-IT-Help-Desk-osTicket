#!/usr/bin/env bash
#
# Build the Windows runtime that lets the drive run on a machine with no
# Python installed and no internet.
#
#   bash tools/build_windows_runtime.sh
#
# Needs an internet connection; run it once. It produces windows-runtime/,
# which tools/make_usb.sh then copies to the drive as windows/.
#
# Two pieces:
#
#   python/    the official Windows "embeddable" Python. A zip, not an
#              installer: it runs from any folder, needs no administrator
#              rights, and touches nothing on the machine. That is what makes
#              "plug in and double-click" possible on a locked-down lab PC.
#   packages/  every dependency, as Windows binaries.
#
# Built from Linux. pip can fetch and unpack wheels for another platform, so
# the drive can be prepared here -- but nothing here can RUN them, so this is
# assembled and checked for completeness, not executed.
#
# The approach is proven: a drive built this way was run on a Windows machine
# and CHECK.bat passed all 21 checks, numpy and torch included. That does not
# excuse checking a NEW build -- a changed package set or a different machine
# can still fail -- so CHECK.bat remains the last step before presenting.

set -euo pipefail

PYVER="${PYVER:-3.12.10}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

OUT="$HERE/windows-runtime"
PY_DIR="$OUT/python"
PKG_DIR="$OUT/packages"
CACHE="$HERE/.cache-windows"

say() { printf '  %s\n' "$*"; }
printf '\n  Building the Windows runtime (Python %s)\n\n' "$PYVER"

command -v curl >/dev/null || { echo "  curl is needed" >&2; exit 1; }
command -v unzip >/dev/null || { echo "  unzip is needed" >&2; exit 1; }

mkdir -p "$CACHE" "$PY_DIR" "$PKG_DIR"

# --- 1. the interpreter -----------------------------------------------------
ZIP="$CACHE/python-$PYVER-embed-amd64.zip"
if [ ! -f "$ZIP" ]; then
  say "downloading embeddable Python $PYVER"
  curl -fsSL -o "$ZIP" \
    "https://www.python.org/ftp/python/$PYVER/python-$PYVER-embed-amd64.zip" \
    || { echo "  could not download Python $PYVER" >&2; exit 1; }
fi
say "unpacking the interpreter"
unzip -oq "$ZIP" -d "$PY_DIR"

[ -f "$PY_DIR/python.exe" ] || { echo "  python.exe is not in that zip" >&2; exit 1; }

# --- 2. the import path -----------------------------------------------------
# The embeddable build reads its entire sys.path from this file and ignores
# everything else -- no site-packages, no PYTHONPATH, no registry. So the
# packages directory and the project root have to be named here or nothing
# imports. Paths are relative to python.exe:
#
#   ..\packages   the dependencies
#   ..\..         the project root, so `import shared` and `import models` work
#
# "import site" is uncommented because several packages ship .pth files that
# are only processed when site runs.
PTH="$(ls "$PY_DIR"/python3*._pth 2>/dev/null | head -1)"
[ -n "$PTH" ] || { echo "  no ._pth file in the embeddable zip" >&2; exit 1; }
STDLIB_ZIP="$(basename "$(ls "$PY_DIR"/python3*.zip | head -1)")"
cat > "$PTH" <<EOF
$STDLIB_ZIP
.
..\\packages
..\\..
import site
EOF
say "import path written to $(basename "$PTH")"

# --- 3. the packages --------------------------------------------------------
# --platform/--python-version make pip resolve for Windows instead of for this
# machine; they require --only-binary, which is fine because everything here
# publishes wheels.
PIP="${PIP:-$HERE/.venv/bin/pip}"
[ -x "$PIP" ] || PIP="pip"

# pip resolves dependencies against THIS machine even when --platform names
# another one. Markers are the problem: cross-building from Linux,
# `platform_system == "Linux"` is true, so torch asks for seven CUDA packages
# a Windows install would never request, and xgboost asks for nvidia-nccl.
# Worse, --target installs are invisible to the next pip run, so installing
# sentence-transformers afterwards pulls torch in again and the whole
# resolution collapses.
#
# So nothing is resolved. The working Linux environment is already the exact
# package set that produced the reported results; its pinned versions are
# taken as the list, and each is fetched as a Windows wheel with --no-deps.
# No resolution means no markers, and the Windows tree ends up holding the
# same versions the thesis was run with -- which is what reproducibility means
# here anyway.
VENV_PIP="$HERE/.venv/bin/pip"
if [ -x "$VENV_PIP" ]; then
  say "taking the package list from the working environment"
  "$VENV_PIP" freeze | grep -viE '^(nvidia|triton|cuda)' > "$CACHE/win-pins.txt"
else
  say "no .venv to copy versions from -- falling back to requirements.txt"
  grep -vE '^(--extra-index-url|#|$)' requirements.txt > "$CACHE/win-pins.txt"
fi

# Windows needs a couple of packages Linux does not: colorama is what click and
# tqdm use for coloured output on a Windows console, and its absence shows up
# as an ImportError at startup rather than as missing colour.
cat >> "$CACHE/win-pins.txt" <<'EXTRA'
colorama
EXTRA

COUNT=$(grep -c . "$CACHE/win-pins.txt")
say "fetching $COUNT Windows packages (torch is ~124 MB) -- no resolution, pinned"
"$PIP" install --target="$PKG_DIR" --upgrade \
  --platform win_amd64 --python-version 3.12 --only-binary=:all: --no-deps \
  -r "$CACHE/win-pins.txt" \
  --extra-index-url https://download.pytorch.org/whl/cpu -q \
  || { echo "  could not fetch the Windows packages" >&2; exit 1; }

# --- 4. trim ----------------------------------------------------------------
# Test suites and bundled headers are a sizeable part of these wheels and
# nothing here imports them. The drive is 3.8 GB with the owner's own files
# already on it.
say "trimming"
find "$PKG_DIR" -type d -name "tests" -prune -exec rm -rf {} + 2>/dev/null || true
find "$PKG_DIR" -type d -name "test" -prune -exec rm -rf {} + 2>/dev/null || true
find "$PKG_DIR" -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
find "$PKG_DIR" -type d -name "include" -path "*torch*" -prune -exec rm -rf {} + 2>/dev/null || true

# --- 5. check ---------------------------------------------------------------
echo
say "checking"
fail=0
for mod in torch numpy scipy sklearn pandas joblib xgboost \
           sentence_transformers transformers matplotlib docx; do
  if [ -d "$PKG_DIR/$mod" ] || ls "$PKG_DIR/$mod"*.py >/dev/null 2>&1 \
     || ls -d "$PKG_DIR/$mod"* >/dev/null 2>&1; then
    printf '    ok    %s\n' "$mod"
  else
    printf '    MISSING  %s\n' "$mod"; fail=1
  fi
done

# torch on Windows is a DLL, not a .so -- if this is a Linux build the whole
# thing is wrong and would fail only on the night.
if ls "$PKG_DIR"/torch/lib/*.dll >/dev/null 2>&1; then
  printf '    ok    torch is a Windows build (.dll present)\n'
else
  printf '    FAIL  torch/lib has no .dll -- that is not a Windows build\n'; fail=1
fi
if ls "$PKG_DIR"/torch/lib/*.so* >/dev/null 2>&1; then
  printf '    FAIL  torch/lib has .so files -- a Linux build got in\n'; fail=1
fi

echo
if [ "$fail" -eq 0 ]; then
  printf '  Done — %s in windows-runtime/\n\n' "$(du -sh "$OUT" | cut -f1)"
  printf '  Now put it on the drive:\n    bash tools/make_usb.sh /media/you/DRIVE\n\n'
  printf '  Assembled on Linux and checked, but not executed -- nothing here\n'
  printf '  can run a Windows binary. Double-click CHECK.bat on the machine\n'
  printf '  you will present from; it runs all of it and says WORKS or not.\n\n'
else
  printf '  Incomplete. Fix the above and re-run.\n\n'
  exit 1
fi
