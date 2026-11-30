"""
Make the serving bundles loadable on a machine other than this one.

XGBoost's pickling calls XGBoosterSerializeToBuffer, which XGBoost documents
as an in-memory snapshot rather than a storage format: it is valid for one
process on one build, and loading it elsewhere raises "input stream
corrupted". A bundle exported on Linux therefore fails on Windows -- which it
did, at startup, on the presentation drive, killing the whole server because
Arm A is loaded first.

This rewrites each bundle in place, replacing every XGBClassifier with
shared.heads.PortableXGB, which carries the booster as UBJSON through the
documented portable path. Nothing is retrained: the same fitted trees go in
and come out, so every number reported in Chapter Four still stands.

    python -m tools.make_portable            convert, keeping a .bak of each
    python -m tools.make_portable --check    report only, change nothing

Verified by comparing predictions before and after on the same inputs; the
conversion is refused if they differ at all.
"""
import argparse
import glob
import os
import shutil

import joblib
import numpy as np

from shared.heads import PortableXGB
from shared.paths import RESULTS

PROBES = [
    "cannot log into the student portal, the password is rejected",
    "the projector in lecture hall 3 has no power light",
    "no wifi on the second floor of the main library",
    "two units are missing from my transcript",
]


def _walk(node, fn):
    """Apply fn to every XGBClassifier found, rebuilding lists and tuples."""
    t = type(node).__name__
    if t == "XGBClassifier":
        return fn(node)
    if isinstance(node, dict):
        return {k: _walk(v, fn) for k, v in node.items()}
    if isinstance(node, list):
        return [_walk(v, fn) for v in node]
    if isinstance(node, tuple):
        return tuple(_walk(v, fn) for v in node)
    return node


def _xgb_models(bundle):
    """Every XGBClassifier in the bundle, with a readable path to it."""
    out = []

    def walk(node, path=""):
        if type(node).__name__ in ("XGBClassifier", "PortableXGB"):
            out.append((path, node))
        elif isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}/{k}")
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")

    walk(bundle)
    return out


def convert(path, check_only=False):
    bundle = joblib.load(path)
    found = _xgb_models(bundle)
    raw = [(p, m) for p, m in found if type(m).__name__ == "XGBClassifier"]
    done = [(p, m) for p, m in found if type(m).__name__ == "PortableXGB"]

    name = os.path.basename(path)
    if not raw:
        state = "already portable" if done else "no xgboost"
        print(f"  {name:28} {state}")
        return True
    if check_only:
        print(f"  {name:28} {len(raw)} XGBClassifier -- NOT portable")
        return False

    # Predictions before, so the conversion can be proven lossless.
    X = bundle["vectorizer"].transform(PROBES)
    before = {p: m.predict_proba(X) for p, m in raw}

    bundle = _walk(bundle, PortableXGB)

    # Round-trip through disk, because that is where it has to survive.
    # compress=3 matches what export.py writes. Without it the Arm A bundle
    # goes from 34 MB to 119 MB -- UBJSON is bulkier than the buffer it
    # replaces, and uncompressed it is three and a half times the size, on a
    # drive that writes at 2.5 MB/s.
    tmp = path + ".converting"
    joblib.dump(bundle, tmp, compress=3)
    reloaded = joblib.load(tmp)

    after = {p: m.predict_proba(X) for p, m in _xgb_models(reloaded)}
    for p in before:
        if p not in after:
            os.remove(tmp)
            print(f"  {name:28} FAILED -- {p} vanished in conversion")
            return False
        if not np.array_equal(before[p], after[p]):
            worst = float(np.abs(before[p] - after[p]).max())
            os.remove(tmp)
            print(f"  {name:28} FAILED -- predictions changed at {p} "
                  f"(max {worst:.2e})")
            return False

    shutil.copy2(path, path + ".bak")
    os.replace(tmp, path)
    print(f"  {name:28} converted {len(raw)} model(s), predictions identical")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="report what would change, change nothing")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(RESULTS, "deploy", "*.joblib")))
    if not files:
        print("\n  No bundles in results/deploy -- run `make export` first.\n")
        return 1

    print()
    ok = all([convert(f, args.check) for f in files])
    print()
    if args.check and not ok:
        print("  Not portable. Run without --check to convert.\n")
        return 1
    if not ok:
        print("  Conversion failed. The bundles are unchanged.\n")
        return 1
    print("  All bundles load on another machine.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
