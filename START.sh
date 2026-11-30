#!/usr/bin/env bash
#
# Start the prototype from wherever this file is sitting -- a USB drive, a
# copied folder, a fresh clone. Opens the browser when it is ready.
#
#   bash START.sh
#
# Why a script rather than something to double-click: a USB drive is normally
# formatted FAT32, which cannot record that a file is executable. The desktop
# will therefore refuse to run this by clicking it however the permissions are
# set. Run it from a terminal, or use the desktop shortcut that
# tools/make_shortcut.sh installs on the machine's own disk, where the
# executable bit does survive.
#
# No internet is needed. Everything installs from wheels/ and the one
# sentence-transformer model travels in model-cache/.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PORT="${PORT:-8000}"
say() { printf '  %s\n' "$*"; }
die() { printf '\n  %s\n\n' "$*" >&2; exit 1; }

printf '\n  ICT Help Desk prototype\n  %s\n\n' "$HERE"

# --- python ----------------------------------------------------------------
# The wheels are built for CPython 3.12 (cp312). On another version pip will
# reject every one of them, and the error it gives is about "no matching
# distribution" rather than about the version, so check it here and say so.
command -v python3 >/dev/null 2>&1 || die "python3 is not installed on this machine."
PYV="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [ "$PYV" != "3.12" ]; then
  die "This drive carries Python 3.12 packages; this machine has $PYV.
  Either run it on a 3.12 machine, or install with an internet connection:
      python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
fi

# --- where the environment lives -------------------------------------------
# Not on this drive. A virtual environment is built from symlinks and records
# absolute paths, and FAT32 stores neither -- it would break the moment the
# drive mounted at a different letter or path. So it is built once on the
# host machine's own disk, and every later run finds it already there.
VENV="${MSC_VENV:-$HOME/.cache/msc-ticket-ml/venv}"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
  say "First run on this machine -- setting up (a few minutes, no internet needed)."
  mkdir -p "$(dirname "$VENV")"
  python3 -m venv "$VENV" || die "Could not create the environment at $VENV"
  "$VENV/bin/pip" install --quiet --upgrade pip 2>/dev/null || true

  # xgboost declares an NVIDIA package on Linux that this project never uses --
  # it runs on the CPU throughout. Installed without its dependencies so the
  # offline install does not stop looking for a CUDA library that is not here
  # and would not be used if it were.
  say "installing xgboost"
  "$VENV/bin/pip" install --quiet --no-index --find-links="$HERE/wheels" \
      --no-deps xgboost==3.4.1 || die "Could not install xgboost from wheels/"

  say "installing everything else (torch is large, give it a minute)"
  grep -v '^xgboost' requirements.txt > "$VENV/.req.txt"
  "$VENV/bin/pip" install --quiet --no-index --find-links="$HERE/wheels" \
      -r "$VENV/.req.txt" || die "Could not install from wheels/"
  say "done -- later runs start immediately."
  echo
fi

# --- keep it offline --------------------------------------------------------
# The model is on the drive. Without these the first encode would try to reach
# huggingface.co and hang on a venue network that lets nothing out.
export HF_HOME="$HERE/model-cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

[ -d "$HERE/model-cache" ] || say "note: model-cache/ is missing -- Arm B will not run."

# --- serve ------------------------------------------------------------------
cleanup() { [ -n "${SRV:-}" ] && kill "$SRV" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

ARGS=(--port "$PORT")
[ "${LAN:-}" = "1" ] && ARGS+=(--lan --auth)

"$PY" -m models.end_to_end.serve "${ARGS[@]}" &
SRV=$!

# Wait for it to answer rather than guessing how long the models take to load,
# so the browser never opens on a connection-refused page.
URL="http://127.0.0.1:$PORT/submit"
for _ in $(seq 1 90); do
  if curl -fsS -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/" 2>/dev/null; then
    command -v xdg-open >/dev/null 2>&1 && xdg-open "$URL" >/dev/null 2>&1 || true
    break
  fi
  kill -0 "$SRV" 2>/dev/null || die "The server stopped while starting up."
  sleep 1
done

printf '\n  Ready — %s\n  Press Ctrl+C to stop.\n\n' "$URL"
wait "$SRV"
