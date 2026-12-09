"""
Does this actually work on this Windows machine?

Run by CHECK.bat. It answers the one question a drive built on Linux cannot
answer for itself: whether the Windows binaries load and the models run here.

It is deliberately not subtle. Every step prints PASS or FAIL with the reason,
and the last line is a single verdict, because the person running this is
standing in a lecture room deciding whether to present from this drive.

The numeric packages are checked first and separately. They are the ones that
could not be exercised when the drive was built -- the Linux machine that
assembled it has no way to execute a Windows binary -- so if anything is
wrong, it is most likely here.
"""
import os
import sys
import time
import traceback

OK, BAD = [], []


def step(label, fn):
    """Run one check, print the outcome, never stop on failure."""
    start = time.time()
    try:
        detail = fn() or ""
        took = time.time() - start
        mark = f"  PASS  {label:38}"
        print(f"{mark} {detail}" + (f"  [{took:.1f}s]" if took > 1 else ""))
        OK.append(label)
        return True
    except Exception as e:
        print(f"  FAIL  {label:38} {type(e).__name__}: {e}")
        BAD.append((label, e))
        return False


def main():
    print()
    print("  " + "=" * 64)
    print("  ICT Help Desk prototype - checking this Windows machine")
    print("  " + "=" * 64)
    print()

    bits = "64-bit" if sys.maxsize > 2 ** 32 else "32-BIT"
    print(f"  python   {sys.version.split()[0]}  {sys.platform}  {bits}")
    print(f"  folder   {os.getcwd()}")
    print()

    if sys.maxsize <= 2 ** 32:
        print("  The 32-bit interpreter is running. The packages on this drive")
        print("  are 64-bit and will not load. The drive was built wrong.")
        return 1

    # --- the packages that could not be tested when the drive was built -----
    print("  Numeric packages (not testable when this drive was built)")
    for name in ("numpy", "scipy", "sklearn", "pandas", "torch", "xgboost"):
        def load(n=name):
            m = __import__(n)
            return getattr(m, "__version__", "")
        step(name, load)

    print()
    print("  Everything else")
    for name in ("joblib", "transformers", "sentence_transformers",
                 "matplotlib", "docx", "sqlite3"):
        def load(n=name):
            m = __import__(n)
            return getattr(m, "__version__", "")
        step(name, load)

    if BAD:
        print()
        print("  Stopping: the packages above have to load before anything else")
        print("  can be checked.")
        return verdict()

    # --- arithmetic, not just imports ---------------------------------------
    print()
    print("  Do they compute")

    def numpy_works():
        import numpy as np
        a = np.arange(12, dtype=float).reshape(3, 4)
        assert abs(a.sum() - 66.0) < 1e-9, "numpy arithmetic is wrong"
        return f"sum of 0..11 = {a.sum():.0f}"
    step("numpy arithmetic", numpy_works)

    def torch_works():
        import torch
        t = torch.ones(4, 5) * 3
        assert abs(t.sum().item() - 60.0) < 1e-6, "torch arithmetic is wrong"
        return f"torch {torch.__version__}, 4x5 ones x3 = {t.sum().item():.0f}"
    step("torch forward pass", torch_works)

    # --- the project itself -------------------------------------------------
    print()
    print("  This project")

    def model_cache():
        # On the drive, HF_HOME points at model-cache\ beside the project and
        # must exist. On an ordinary checkout it is unset and the model comes
        # from the user's own cache, which is correct and not a failure -- so
        # this reports where the model will come from rather than insisting on
        # one answer. Whether it actually loads is settled further down, by
        # loading it.
        where = os.environ.get("HF_HOME")
        if not where:
            return "not set -- will use this machine's own cache"
        assert os.path.isdir(where), f"HF_HOME points nowhere: {where}"
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        return ("on this drive" + ("" if offline else ", but HF_HUB_OFFLINE is not"
                                   " set -- it may try the network"))
    step("where the model comes from", model_cache)

    def bundles():
        from shared.paths import RESULTS
        need = ["end_to_end", "classification", "routing", "recommendation",
                "autoresolve"]
        missing = [n for n in need
                   if not os.path.exists(os.path.join(RESULTS, "deploy", n + ".joblib"))]
        assert not missing, "missing bundles: " + ", ".join(missing)
        return "all five trained models are present"
    step("trained models on the drive", bundles)

    # Checking the files exist is not checking they load, and the difference
    # is not academic: an earlier version of this test passed on a machine
    # where Arm A's bundle could not be unpickled at all, because XGBoost's
    # pickle format does not survive the move from the machine that built it.
    # The three Arm B bundles have no XGBoost in them, so they loaded, and the
    # one that mattered was never opened. RUN.bat then died at startup.
    def load_bundles():
        import joblib
        from shared.paths import RESULTS
        loaded = []
        for n in ("end_to_end", "classification", "routing", "recommendation",
                  "autoresolve"):
            joblib.load(os.path.join(RESULTS, "deploy", n + ".joblib"))
            loaded.append(n)
        return f"{len(loaded)} bundles unpickled, Arm A included"
    step("every bundle actually loads", load_bundles)

    def database():
        from shared import db
        s = db.stats()
        return f"{s['total']} tickets in the queue"
    step("ticket database opens", database)

    # The real thing: the sentence-transformer loads from the drive and a
    # ticket is scored. This is what the presentation depends on.
    scored = {}

    def encoder():
        from shared.serving import ticket_frame
        scored["frame"] = ticket_frame(
            "Cannot log into the student portal",
            "Since Monday the portal rejects my password. I reset it twice.")
        return "sentence-transformer loaded from this drive"
    step("loading the encoder (slow first time)", encoder)

    if "frame" in scored:
        def classify():
            from models.classification.predict import predict as p1
            r = p1(frame=scored["frame"])
            scored["cat"] = r
            return f"category: {r['label']} ({r['confidence']})"
        step("B1 scores a ticket", classify)

        if "cat" in scored:
            def route():
                from models.routing.predict import predict as p2
                r = p2(frame=scored["frame"],
                       category=scored["cat"].get("proba_vector"))
                where = r.get("first_line") if r.get("abstain") else r["label"]
                return f"team: {where}" + (" (abstained)" if r.get("abstain") else "")
            step("B2 routes it", route)

        def recommend():
            from models.recommendation.predict import predict as p3
            r = p3(frame=scored["frame"], category=scored["cat"]["label"])
            scored["rec"] = r
            return f"{len(r.get('resolutions') or [])} past fixes found"
        step("B3 finds past resolutions", recommend)

        # The gate is checked separately and last, because it is the only
        # component whose output is an ACTION. If it fails on this machine the
        # prototype still answers -- every ticket just goes to a person -- so
        # the failure is quiet, and a drive that reported WORKS while silently
        # having stopped automating anything would misrepresent itself in front
        # of an examiner. It is also the component most likely to break on a
        # move between machines: it unpickles a calibrated scikit-learn model.
        if "rec" in scored and "cat" in scored:
            def gate():
                from models.routing.predict import predict as p2
                from models.autoresolve.predict import predict as p4
                b2 = p2(frame=scored["frame"],
                        category=scored["cat"].get("proba_vector"))
                g = p4(scored["cat"], b2, scored["rec"],
                       subject="Cannot log into the student portal",
                       description="Since Monday the portal rejects my password.")
                assert g["action"] in ("auto", "suggest", "escalate"), g["action"]
                return (f"{g['action']} at {g['confidence']:.2f} "
                        f"(threshold {g['threshold']:.2f}, risk bound "
                        f"{g['alpha']})")
            step("B4 decides whether a person is needed", gate)

    return verdict()


def verdict():
    print()
    print("  " + "=" * 64)
    if not BAD:
        print(f"  WORKS. All {len(OK)} checks passed on this machine.")
        print()
        print("  Close this window and double-click RUN.bat to present.")
        print("  " + "=" * 64)
        return 0
    print(f"  PROBLEM. {len(BAD)} of {len(OK) + len(BAD)} checks failed:")
    print()
    for label, err in BAD:
        print(f"    {label}: {type(err).__name__}: {err}")
    print()
    print("  Do not rely on this drive on this machine until that is fixed.")
    print("  The full error for the first failure follows.")
    print("  " + "=" * 64)
    print()
    try:
        raise BAD[0][1]
    except Exception:
        # stdout, not stderr: on a console the two interleave unpredictably
        # and the trace ends up printed above the failures it belongs to.
        traceback.print_exc(file=sys.stdout)
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        print("\n  The check itself crashed:\n")
        traceback.print_exc()
        sys.exit(2)
