#!/usr/bin/env bash
#
# Actually run the Windows runtime, rather than trusting that it assembled.
#
#   bash tools/check_windows_runtime.sh [windows-runtime]
#
# Needs wine. Wine is not Windows, so this proves less than a real machine --
# but it executes the same python.exe against the same packages, and that
# catches the failures worth catching here: a Linux wheel in a Windows tree, a
# missing DLL, an import path that names nothing, a package that unpacked
# wrong. A pass is strong evidence; it is not a substitute for one trial on
# real hardware.
#
# What it cannot tell you: anything about Windows itself -- cmd.exe, the
# console encoding, how the browser opens, whether a lab PC blocks execution
# from removable media.

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RT="${1:-$HERE/windows-runtime}"
PY="$RT/python/python.exe"

command -v wine >/dev/null 2>&1 || {
  echo "  wine is not installed -- cannot execute the Windows build here" >&2
  exit 2
}
[ -f "$PY" ] || { echo "  no python.exe at $PY" >&2; exit 1; }

PREFIX="${WINEPREFIX:-/tmp/claude-wineprefix-$USER}"
mkdir -p "$PREFIX"
run() { WINEDEBUG=-all WINEPREFIX="$PREFIX" timeout 600 wine "$PY" "$@" 2>&1 \
          | grep -viE "^wine:|fontconfig|^[0-9a-f]{4}:(err|fixme|warn):"; }

printf '\n  Running the Windows build under wine\n    %s\n\n' "$RT"

# One process imports everything: a package that breaks another's import only
# shows up when they are loaded together, which is how they will be loaded.
run - <<'PYEOF'
import sys, importlib, traceback
print(f"  python {sys.version.split()[0]} ({sys.platform})")

mods = ["sqlite3", "numpy", "scipy", "sklearn", "pandas", "joblib",
        "torch", "xgboost", "transformers", "sentence_transformers",
        "matplotlib", "docx"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", "")
        print(f"    ok    {m:22} {v}")
    except Exception as e:
        print(f"    FAIL  {m:22} {type(e).__name__}: {e}")
        bad.append(m)

if not bad:
    # sqlite3 backs the ticket queue, and the embeddable build ships it as a
    # separate DLL that is easy to leave behind.
    import sqlite3, tempfile, os
    p = os.path.join(tempfile.gettempdir(), "wincheck.db")
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE IF NOT EXISTS t (a TEXT)")
    c.execute("INSERT INTO t VALUES ('x')"); c.commit()
    print(f"    ok    sqlite3 wrote and read {c.execute('SELECT COUNT(*) FROM t').fetchone()[0]} row(s)")
    c.close(); os.remove(p)

    # A tiny forward pass: torch loading is the real risk, not torch importing.
    import torch
    print(f"    ok    torch {torch.__version__} · {torch.zeros(2,3).sum().item():.0f}")

print("\n  RESULT: " + ("all imports succeeded" if not bad
                        else f"FAILED -- {', '.join(bad)}"))
sys.exit(1 if bad else 0)
PYEOF
rc=$?

echo
if [ "$rc" -eq 0 ]; then
  printf '  The Windows build runs. Still try it once on real Windows:\n'
  printf '  wine does not tell you anything about cmd.exe, the console\n'
  printf '  encoding, or a lab PC that blocks removable media.\n\n'
else
  printf '  Something in the Windows build does not import. Fix it before\n'
  printf '  the drive is relied on.\n\n'
fi
exit "$rc"
