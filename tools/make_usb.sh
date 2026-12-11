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

# The front page, the ticket form and the tracking page are a React build.
# It is NOT built here: `make web` runs npm, npm wants the network, and the
# whole point of this drive is that it does not have one. So it has to exist
# already, and the drive is built from it rather than from its sources.
[ -f web/dist/index.html ] || {
  echo "  web/dist is missing -- the drive would serve a placeholder front" >&2
  echo "  page instead of the real one. Build it first, on a machine with a" >&2
  echo "  network:  make web" >&2
  exit 1
}
if [ -n "$(find web/src web/index.html web/tailwind.config.js -newer web/dist/index.html -print -quit 2>/dev/null)" ]; then
  echo "  web/dist is older than web/src -- rebuild it first:  make web" >&2
  exit 1
fi

# --- the project ------------------------------------------------------------
# .venv and .git are excluded: the first is rebuilt on the host machine and
# would not work from here anyway, the second is history nobody presents.
say "project"
mkdir -p "$OUT"
# web/node_modules is excluded: 66 MB in 3,528 files, and at the 0.13 MB/s
# this drive manages on small files that is half an hour of copying for
# something the drive never runs. web/dist -- the built output, three files
# and 248 KB -- IS copied, because the server reads it directly.
#
# windows-runtime/ is excluded here and copied separately to windows/ below.
# Without this it goes on the drive TWICE -- once as a stray windows-runtime/
# folder and once as windows/ -- which is 1.7 GB instead of 856 MB and fills
# a 3.8 GB stick that already has the owner's files on it.
rsync -rtL --no-perms --no-owner --no-group --modify-window=2 \
  --exclude='.venv/' --exclude='.git/' --exclude='__pycache__/' \
  --exclude='results/cache/' --exclude='*.pyc' --exclude='results/helpdesk.db*' \
  --exclude='windows-runtime/' --exclude='.cache-windows/' \
  --exclude='web/node_modules/' --exclude='web/.vite/' --exclude='*.joblib.bak' \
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
# Shipped as ONE zip rather than 856 MB of unpacked files. Measured on the
# drive this was built for: 2.5 MB/s sequential, 0.13 MB/s for small files.
# The unpacked tree is tens of thousands of small files, so copying it took
# an hour and a half; the zip takes two minutes. Windows unpacks it once to
# its own disk on first run, which is also what makes every later launch fast
# -- Python would otherwise read hundreds of megabytes of packages across a
# 2.5 MB/s link every time. START.sh does the same thing on Linux.
if [ -d windows-runtime/python ]; then
  ZIP="$HERE/.cache-windows/windows-runtime.zip"
  mkdir -p "$(dirname "$ZIP")"
  # Rebuild the zip only when the runtime is newer, since zipping is a minute.
  if [ ! -f "$ZIP" ] || [ -n "$(find windows-runtime -newer "$ZIP" -print -quit 2>/dev/null)" ]; then
    say "packing the Windows runtime (about a minute)"
    rm -f "$ZIP"
    # -1: the drive is the bottleneck, not the processor.
    zip -r -1 -q "$ZIP" windows-runtime || { echo "  zip failed" >&2; exit 1; }
  fi
  say "Windows runtime ($(du -h "$ZIP" | cut -f1) packed)"
  rsync -t --no-perms --no-owner --no-group --modify-window=2 \
    "$ZIP" "$OUT/windows-runtime.zip"
else
  say "no windows-runtime/ -- drive will be Linux-only"
  say "  build it with: bash tools/build_windows_runtime.sh"
fi

# A run interrupted before this exclusion existed leaves the duplicate behind,
# and it is pure waste on a drive this size. Say so rather than silently
# carrying it.
if [ -d "$OUT/windows-runtime" ]; then
  say "NOTE: a stray windows-runtime/ is on the drive from an earlier run"
  say "      ($(du -sh "$OUT/windows-runtime" | cut -f1)). Delete it:"
  say "      rm -rf '$OUT/windows-runtime'"
fi

sync          # FAT32 buffers heavily; force it out before we check or report

# --- check what actually landed ---------------------------------------------
echo
say "checking"
fail=0
check() { if [ "$2" = "$3" ]; then printf '    ok    %s\n' "$1";
          else printf '    FAIL  %s (got %s, expected %s)\n' "$1" "$2" "$3"; fail=1; fi; }

check "wheels"        "$(ls "$OUT"/wheels/*.whl 2>/dev/null | wc -l)" "$(ls wheels/*.whl | wc -l)"
# Counted against this machine rather than against a literal: the number of
# bundles changed when B4 was added, and a hard-coded 4 then reported a
# correct drive as broken.
check "serving bundles" "$(ls "$OUT"/results/deploy/*.joblib 2>/dev/null | wc -l)" "$(ls results/deploy/*.joblib | wc -l)"
check "no symlinks"   "$(find "$OUT" -type l 2>/dev/null | wc -l)" "0"
check "front-end build" "$(ls "$OUT"/web/dist/assets/* 2>/dev/null | wc -l)" "$(ls web/dist/assets/* | wc -l)"
check "no node_modules" "$([ -d "$OUT/web/node_modules" ] && echo yes || echo no)" "no"

for f in START.sh START-HERE.txt requirements.txt results/dashboard.html \
         web/dist/index.html tools/seed_demo.py tools/make_shortcut.sh; do
  [ -f "$OUT/$f" ] && printf '    ok    %s\n' "$f" \
                   || { printf '    FAIL  %s is missing\n' "$f"; fail=1; }
done

# The torch wheel is the one most likely to be truncated: it is 188 MB, and a
# drive pulled out early leaves a short file that installs with a confusing error.
SRC_T=$(stat -c%s wheels/torch-*.whl 2>/dev/null || echo 0)
DST_T=$(stat -c%s "$OUT"/wheels/torch-*.whl 2>/dev/null || echo 0)
check "torch wheel is complete" "$DST_T" "$SRC_T"

if [ -d windows-runtime/python ]; then
  [ -f "$OUT/windows-runtime.zip" ] && printf '    ok    windows-runtime.zip\n' \
    || { printf '    FAIL  windows-runtime.zip is missing\n'; fail=1; }
  for b in RUN.bat CHECK.bat SEED.bat windows/_runtime.bat; do
    [ -f "$OUT/$b" ] && printf '    ok    %s\n' "$b" \
      || { printf '    FAIL  %s is missing\n' "$b"; fail=1; }
  done
  # A zip truncated by an interrupted copy unpacks to nothing on the night.
  SRC_Z=$(stat -c%s "$HERE/.cache-windows/windows-runtime.zip" 2>/dev/null || echo 0)
  DST_Z=$(stat -c%s "$OUT/windows-runtime.zip" 2>/dev/null || echo 0)
  if [ "$SRC_Z" = "$DST_Z" ] && [ "$SRC_Z" != 0 ]; then
    printf '    ok    the zip is complete (%s bytes)\n' "$DST_Z"
  else
    printf '    FAIL  the zip is truncated: %s of %s bytes\n' "$DST_Z" "$SRC_Z"; fail=1
  fi
  if unzip -tqq "$OUT/windows-runtime.zip" >/dev/null 2>&1; then
    printf '    ok    the zip opens and its contents verify\n'
  else
    printf '    FAIL  the zip on the drive is corrupt\n'; fail=1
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
