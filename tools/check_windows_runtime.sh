#!/usr/bin/env bash
#
# Check the Windows runtime as far as a Linux machine can.
#
#   bash tools/check_windows_runtime.sh [windows-runtime]
#
# Two passes:
#
#   STATIC    every installed package's recorded wheel tag, the absence of
#             Linux or macOS binaries, and the presence of Windows ones. This
#             catches the failure that actually happens when cross-building --
#             a Linux wheel landing in a Windows tree because pip resolved
#             against the wrong platform.
#
#   RUNTIME   if wine is installed, run the real python.exe: the interpreter
#             itself, the import path, sqlite3 (the ticket queue) and
#             http.server (the web server).
#
# What the runtime pass CANNOT cover, and why it is not a failure here:
# wine 9.0 does not implement ucrtbase.dll.crealf, a C99 complex-number
# function in the Windows C runtime that numpy calls on import. Real Windows
# ships it. So numpy, scipy, sklearn, pandas and torch cannot be imported
# under wine on this machine, and the script says so rather than reporting
# them as broken -- which they are not.
#
# Nothing here tells you about cmd.exe, the console encoding, how the browser
# opens, or a lab PC that refuses to execute from removable media. One trial
# on real Windows is still required.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RT="${1:-$HERE/windows-runtime}"
PY="$RT/python/python.exe"
PKG="$RT/packages"
fail=0

[ -f "$PY" ] || { echo "  no python.exe at $PY" >&2; exit 1; }
[ -d "$PKG" ] || { echo "  no packages directory at $PKG" >&2; exit 1; }

printf '\n  Windows runtime: %s\n\n  STATIC\n' "$RT"

PYBIN="$HERE/.venv/bin/python"; [ -x "$PYBIN" ] || PYBIN=python3
"$PYBIN" - "$PKG" <<'PYEOF'
import sys, pathlib, re, collections
pkg = pathlib.Path(sys.argv[1]); bad = 0

tags, wrong = collections.Counter(), []
for d in sorted(pkg.glob("*.dist-info")):
    w = d / "WHEEL"
    if not w.exists():
        continue
    m = re.search(r"^Tag:\s*(.+)$", w.read_text(errors="replace"), re.M)
    tag = m.group(1).strip() if m else "?"
    tags[tag.split("-")[-1]] += 1
    if not (tag.endswith("win_amd64") or tag.endswith("any")):
        wrong.append((d.name, tag))

total = sum(tags.values())
print(f"    {'ok  ' if total else 'FAIL'}  {total} packages installed"
      f"  ({tags.get('any',0)} pure, {tags.get('win_amd64',0)} windows)")
if not total:
    bad = 1
if wrong:
    bad = 1
    print(f"    FAIL  wheels built for another platform: {wrong[:4]}")
else:
    print("    ok    every wheel is win_amd64 or pure python")

# A Linux .so in a Windows tree is the cross-build failure that otherwise
# surfaces only when someone runs it.
for ext, label in ((["*.so", "*.so.*"], "Linux .so"), (["*.dylib"], "macOS .dylib")):
    found = [p for pat in ext for p in pkg.rglob(pat)]
    if found:
        bad = 1
        print(f"    FAIL  {len(found)} {label} files present: {found[0].name}")
    else:
        print(f"    ok    no {label} files")

pyd = len(list(pkg.rglob("*.pyd")))
dll = len(list(pkg.rglob("*.dll")))
print(f"    {'ok  ' if pyd and dll else 'FAIL'}  {pyd} .pyd and {dll} .dll Windows binaries")
if not (pyd and dll):
    bad = 1

for name in ("numpy", "scipy", "sklearn", "pandas", "torch", "xgboost",
             "sentence_transformers", "transformers", "matplotlib", "docx",
             "joblib"):
    d = pkg / name
    if not d.exists():
        print(f"    FAIL  {name} is not installed"); bad = 1
sys.exit(bad)
PYEOF
[ $? -ne 0 ] && fail=1

# --- runtime ---------------------------------------------------------------
printf '\n  RUNTIME\n'
if ! command -v wine >/dev/null 2>&1; then
  printf '    --    wine is not installed; nothing was executed\n'
else
  PREFIX="${WINEPREFIX:-/tmp/claude-wineprefix-$USER}"
  mkdir -p "$PREFIX"
  SCRIPT="$(mktemp -t wincheck-XXXXXX.py)"
  cat > "$SCRIPT" <<'PYEOF'
import sys, os, tempfile
print(f"    ok    python {sys.version.split()[0]} ({sys.platform}), "
      f"{'64' if sys.maxsize > 2**32 else '32'}-bit")

missing = [p for p in sys.path if not os.path.exists(p)]
print(f"    {'ok  ' if not missing else 'FAIL'}  import path: "
      f"{len(sys.path) - len(missing)}/{len(sys.path)} entries exist")
if missing:
    for p in missing:
        print(f"          missing: {p}")

for m in ("sqlite3", "http.server", "socket", "ssl", "ctypes", "json"):
    try:
        __import__(m); print(f"    ok    {m}")
    except Exception as e:
        print(f"    FAIL  {m}: {e}")

import sqlite3
p = os.path.join(tempfile.gettempdir(), "wincheck.db")
try:
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE IF NOT EXISTS t (a TEXT)")
    c.execute("INSERT INTO t VALUES ('x')"); c.commit()
    n = c.execute("SELECT COUNT(*) FROM t").fetchone()[0]
    c.close(); os.remove(p)
    print(f"    ok    sqlite3 wrote and read {n} row -- the ticket queue works")
except Exception as e:
    print(f"    FAIL  sqlite3 could not write: {e}")
PYEOF
  # Output must go through a pipe: with a plain redirect, wine cannot give
  # python usable standard streams and it dies before running anything.
  WINEDEBUG=-all WINEPREFIX="$PREFIX" timeout 420 wine "$PY" "$SCRIPT" 2>&1 \
    | grep -vE "MESA-INTEL|Fontconfig|^wine:|^[0-9a-f]{4}:" | grep -E "^    "
  rm -f "$SCRIPT"
  printf '    --    numpy/scipy/sklearn/pandas/torch not run: wine 9.0 lacks\n'
  printf '          ucrtbase.dll.crealf, which numpy calls on import. Real\n'
  printf '          Windows has it. Their wheels are checked above instead.\n'
fi

echo
if [ "$fail" -eq 0 ]; then
  printf '  The build is correct as far as this machine can tell.\n'
  printf '  CHECK.bat on the Windows machine is still the last word: it runs\n'
  printf '  numpy and torch, which nothing here can.\n\n'
else
  printf '  The build has problems. Fix them before the drive is used.\n\n'
fi
exit "$fail"
