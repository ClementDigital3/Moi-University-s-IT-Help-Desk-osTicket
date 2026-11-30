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
# assembled and checked for completeness, not executed. It has to be tried on
# a real Windows machine once before it is relied on.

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

# --platform tells pip which WHEELS are compatible, but it does not change how
# dependency markers are evaluated: those are read against the machine pip is
# running on. Cross-building from Linux, `platform_system == "Linux"` is
# therefore true, and torch asks for seven CUDA packages that a Windows install
# would never request -- cuda-toolkit, cudnn, nccl, cusparselt, nvshmem,
# cuda-bindings, triton -- none of which this project uses even on Linux,
# because it is CPU throughout. xgboost does the same with nvidia-nccl-cu13.
#
# So both are installed without dependencies, and torch's REAL Windows
# requirements -- the unmarked entries in its own metadata -- are named here
# instead. xgboost needs only numpy and scipy, which the main install brings.
#
# If torch is upgraded, re-read this list from the Windows wheel:
#   unzip -p torch-*win_amd64.whl '*/METADATA' | grep '^Requires-Dist' | grep -v ';'
TORCH_WIN_DEPS="filelock typing-extensions>=4.10.0 setuptools>=77.0.3 \
sympy>=1.13.3 networkx>=2.5.1 jinja2 fsspec>=0.8.5"

say "fetching torch (~124 MB) without its Linux-only CUDA dependencies"
"$PIP" install --target="$PKG_DIR" --upgrade \
  --platform win_amd64 --python-version 3.12 --only-binary=:all: \
  --no-deps torch==2.14.0+cpu \
  --extra-index-url https://download.pytorch.org/whl/cpu -q \
  || { echo "  could not fetch the Windows torch wheel" >&2; exit 1; }

say "fetching xgboost"
"$PIP" install --target="$PKG_DIR" --upgrade \
  --platform win_amd64 --python-version 3.12 --only-binary=:all: \
  --no-deps xgboost==3.4.1 -q \
  || { echo "  could not fetch the Windows xgboost wheel" >&2; exit 1; }

say "fetching everything else"
grep -vE '^(xgboost|torch|--extra-index-url)' requirements.txt > "$CACHE/req-win.txt"
# shellcheck disable=SC2086
"$PIP" install --target="$PKG_DIR" --upgrade \
  --platform win_amd64 --python-version 3.12 --only-binary=:all: \
  -r "$CACHE/req-win.txt" $TORCH_WIN_DEPS -q \
  || { echo "  could not fetch the remaining Windows packages" >&2; exit 1; }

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
  printf '  Assembled on Linux and checked, but NOT run -- try it on a Windows\n'
  printf '  machine once before relying on it.\n\n'
else
  printf '  Incomplete. Fix the above and re-run.\n\n'
  exit 1
fi
