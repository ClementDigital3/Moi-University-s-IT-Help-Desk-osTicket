#!/usr/bin/env bash
#
# Build the presentation drive.
#
#   bash tools/make_usb.sh /media/you/DRIVE
#
# Copies the project, the offline wheels and the sentence-transformer model to
# a drive that will run with no internet, then checks what landed rather than
# assuming the copy worked. It never deletes anything already on the drive --
# there is no --delete anywhere in here, because these drives usually have the
# owner's own files on them.
#
# Re-running it is cheap and safe: rsync copies only what changed. Worth doing
# the morning of a presentation, because a FAT32 drive pulled out without
# ejecting can lose a directory wholesale, and it does not warn you.

set -euo pipefail

DEST="${1:-}"
[ -n "$DEST" ] || {
  echo "usage: bash tools/make_usb.sh /path/to/drive" >&2
  exit 1
}
[ -d "$DEST" ] || { echo "no such drive: $DEST" >&2; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
OUT="$DEST/msc-ticket-ml"
MODEL="$HOME/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"

say() { printf '  %s\n' "$*"; }
printf '\n  Building the presentation drive\n    %s\n\n' "$OUT"

# --- space -----------------------------------------------------------------
# 700 MB for the Linux side; the Windows runtime roughly doubles it.
NEED=700
[ -d windows-runtime/python ] && NEED=1700
FREE=$(df -Pm "$DEST" | awk 'NR==2 {print $4}')
[ "$FREE" -ge "$NEED" ] || {
  echo "  only ${FREE} MB free on that drive; about ${NEED} MB is needed" >&2
  exit 1
}

[ -d wheels ] && [ "$(ls wheels/*.whl 2>/dev/null | wc -l)" -gt 0 ] || {
  echo "  wheels/ is empty -- see SETUP.md for the pip download commands" >&2
  exit 1
}

# --- the project ------------------------------------------------------------
# .venv and .git are excluded: the first is rebuilt on the host machine and
# would not work from here anyway, the second is history nobody presents.
say "project"
mkdir -p "$OUT"
rsync -rtL --no-perms --no-owner --no-group --modify-window=2 \
  --exclude='.venv/' --exclude='.git/' --exclude='__pycache__/' \
  --exclude='results/cache/' --exclude='*.pyc' --exclude='results/helpdesk.db*' \
  ./ "$OUT/"

# --- the model --------------------------------------------------------------
# -L resolves the symlinks Hugging Face uses, which FAT32 cannot store; once
# resolved, blobs/ is a second copy of the same bytes and is left behind.
if [ -d "$MODEL" ]; then
  say "model (88 MB, symlinks resolved)"
  mkdir -p "$OUT/model-cache/hub/models--sentence-transformers--all-MiniLM-L6-v2"
  rsync -rtL --no-perms --no-owner --no-group --exclude='blobs/' \
    "$MODEL/" "$OUT/model-cache/hub/models--sentence-transformers--all-MiniLM-L6-v2/"
else
  say "WARNING: the model is not in this machine's cache -- Arm B will not run"
fi

# --- the Windows runtime ----------------------------------------------------
# Optional: the drive still works on Linux without it. With it, the drive runs
# on a Windows machine that has no Python and no internet -- which is what a
# borrowed lecture-room PC usually is.
if [ -d windows-runtime/python ]; then
  say "Windows runtime"
  mkdir -p "$OUT/windows"
  rsync -rtL --no-perms --no-owner --no-group --modify-window=2 \
    windows-runtime/ "$OUT/windows/"
else
  say "no windows-runtime/ -- drive will be Linux-only"
  say "  build it with: bash tools/build_windows_runtime.sh"
fi

sync          # FAT32 buffers heavily; force it out before we check or report

# --- check what actually landed ---------------------------------------------
echo
say "checking"
fail=0
check() { if [ "$2" = "$3" ]; then printf '    ok    %s\n' "$1";
          else printf '    FAIL  %s (got %s, expected %s)\n' "$1" "$2" "$3"; fail=1; fi; }

check "wheels"        "$(ls "$OUT"/wheels/*.whl 2>/dev/null | wc -l)" "$(ls wheels/*.whl | wc -l)"
check "serving bundles" "$(ls "$OUT"/results/deploy/*.joblib 2>/dev/null | wc -l)" "4"
check "no symlinks"   "$(find "$OUT" -type l 2>/dev/null | wc -l)" "0"

for f in START.sh START-HERE.txt requirements.txt results/dashboard.html \
         tools/seed_demo.py tools/make_shortcut.sh; do
  [ -f "$OUT/$f" ] && printf '    ok    %s\n' "$f" \
                   || { printf '    FAIL  %s is missing\n' "$f"; fail=1; }
done

# The torch wheel is the one most likely to be truncated: it is 188 MB, and a
# drive pulled out early leaves a short file that installs with a confusing error.
SRC_T=$(stat -c%s wheels/torch-*.whl 2>/dev/null || echo 0)
DST_T=$(stat -c%s "$OUT"/wheels/torch-*.whl 2>/dev/null || echo 0)
check "torch wheel is complete" "$DST_T" "$SRC_T"

if [ -d windows-runtime/python ]; then
  [ -f "$OUT/windows/python/python.exe" ] && printf '    ok    windows/python/python.exe\n' \
    || { printf '    FAIL  windows/python/python.exe is missing\n'; fail=1; }
  [ -f "$OUT/RUN.bat" ] && printf '    ok    RUN.bat\n' \
    || { printf '    FAIL  RUN.bat is missing\n'; fail=1; }
  # The path file is what makes the embeddable build see the packages at all.
  if grep -q "packages" "$OUT"/windows/python/python3*._pth 2>/dev/null; then
    printf '    ok    the import path names packages\n'
  else
    printf '    FAIL  windows/python/python3xx._pth does not name packages\n'; fail=1
  fi
  if ls "$OUT"/windows/packages/torch/lib/*.dll >/dev/null 2>&1; then
    printf '    ok    windows torch is a Windows build\n'
  else
    printf '    FAIL  windows/packages/torch has no .dll\n'; fail=1
  fi
fi

echo
if [ "$fail" -eq 0 ]; then
  printf '  Done — %s on the drive.\n\n' "$(du -sh "$OUT" | cut -f1)"
  printf '  On the presenting machine:\n'
  printf '    cd "%s"\n' "$OUT"
  printf '    bash START.sh            (Linux)\n'
  [ -d windows-runtime/python ] && printf '    double-click RUN.bat     (Windows)\n'
  printf '\n'
  printf '  Eject it properly. This is FAT32: pulling it out while it is\n'
  printf '  mounted can lose the whole folder without saying anything.\n\n'
else
  printf '  Something did not copy. Re-run this; rsync will fill the gaps.\n\n'
  exit 1
fi
