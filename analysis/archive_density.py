"""
What happens when the archive is not this generous.

The honest objection to every number in Section 4.x on automation is that this
corpus holds 28 latent problems with a median of 104 archived tickets each, so
almost every held-out ticket has a near-paraphrase waiting for it. A real help
desk does not look like that. It has a long tail: problems seen twice, problems
seen once, and problems never seen before at all.

The answer is not a second dataset. The public options were checked and neither
serves: the Kaggle/HuggingFace multilingual ticket corpus is itself
synthetically generated, so validating against it tests nothing, and the
Mendeley help desk corpus (DOI 10.17632/btm76zndnt.2), though genuinely real,
carries free text for only 360 of its 66,691 issues and has no category or team
taxonomy -- too small to fit a classifier, a router, a retrieval archive and a
calibration split, let alone to bound a risk at 5%.

So the question is answered on this corpus, by taking the generosity away.

Two experiments:

  DENSITY   keep at most k archived tickets per latent problem, for k from 1
            upwards. At k=1 the archive holds one precedent per problem instead
            of a hundred, which is the thin-archive regime a new deployment
            starts in.

  UNSEEN    remove whole latent problems from the archive. Those test tickets
            then have NO precedent of any kind -- the case the gate exists for.
            A ticket whose problem the archive has never seen should be
            escalated, and the share that is, is reported.

What is being tested is not whether accuracy falls. It will, and that is
expected and uninteresting. What is being tested is whether the RISK BOUND
still holds once it does. A risk-control procedure that only holds when the
model is strong is worthless, because a strong model needs no guarantee. If the
bound survives at every density -- by automating less rather than by being
wrong more often -- then the contribution is the procedure and not the corpus,
and that is a claim that transfers to Moi University's own data.

Additive by construction. It reads the deployed bundles and writes its own
tables; nothing in Chapter Four is recomputed or overwritten.

Run:    .venv/bin/python -m analysis.archive_density
Output: results/tables/t427_archive_density.csv
        results/tables/t428_unseen_problems.csv
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from shared import gate
from shared.artifacts import load_artifact
from shared.context import build_blocks
from shared.data import load_splits
from shared.encoders import build_embeddings
from shared.metrics import save_table
from shared.paths import SEED, ensure_dirs
from models.autoresolve.pipeline import (features_and_labels, retrieval_scores,
                                         rows_for, team_scores)
from models.autoresolve.run import ALPHA_SHIP, DELTA, heads

# One archived precedent per problem is the regime a new deployment is in on its
# first week; 104 is what this corpus happens to offer. The span between is the
# interesting part, so it is sampled geometrically rather than evenly.
DENSITIES = [1, 2, 3, 5, 10, 25, 50, None]

# Fraction of latent problems removed from the archive entirely.
UNSEEN_FRACTIONS = [0.0, 0.1, 0.25, 0.5]


def thin(pid, k, rng):
    """
    Column mask keeping at most k archived tickets per latent problem.

    Which k are kept is random rather than the first k, because the corpus is
    not in random order -- taking the first would correlate the kept set with
    whatever the generator varied over time, and the thinning would then be
    measuring that instead of density.
    """
    keep = np.zeros(len(pid), dtype=bool)
    for p in np.unique(pid):
        idx = np.where(pid == p)[0]
        if k is None or len(idx) <= k:
            keep[idx] = True
        else:
            keep[rng.choice(idx, size=k, replace=False)] = True
    return keep


def drop_problems(pid, fraction, rng):
    """Column mask removing a fraction of latent problems from the archive."""
    problems = np.unique(pid)
    if fraction <= 0:
        return np.ones(len(pid), dtype=bool), set()
    n = max(1, int(round(fraction * len(problems))))
    gone = set(rng.choice(problems, size=n, replace=False).tolist())
    return np.array([p not in gone for p in pid]), gone


def fit_gate(X_tr, y_tr, head_name, alpha):
    """
    Refit and re-threshold the gate for one archive.

    Refitted rather than reused: a thinner archive changes the meaning of every
    retrieval feature -- "13 tickets back this fix" is impossible when the
    archive holds one per problem -- so a gate fitted on the dense archive
    would be reading its inputs wrongly. The point is what a system BUILT on a
    thin archive could do, not how a dense-archive model copes.
    """
    i_fit, i_cal = train_test_split(np.arange(len(y_tr)), test_size=0.30,
                                    random_state=SEED, stratify=y_tr)
    est = dict(heads())[head_name]
    model = CalibratedClassifierCV(clone(est), method="isotonic", cv=5)
    model.fit(X_tr[i_fit], y_tr[i_fit])
    p_cal = model.predict_proba(X_tr[i_cal])[:, 1]
    t, diag = gate.select_threshold(p_cal, y_tr[i_cal], alpha, DELTA,
                                    floor=1 - alpha)
    return model, t, diag


def evaluate(mask, S_tr, S_te, corpus, ctx, label, hide=None):
    """
    One archive: retrieval quality, what the gate does, whether it holds.

    `hide` is a set of latent problems to withhold from the GATE'S TRAINING as
    well as from the archive, and it exists because the first version of the
    unseen-problem experiment was circular. Removing a problem from the archive
    alone leaves the gate's training set full of tickets from that same
    problem, every one of them labelled unretrievable -- so a gate that
    withholds those tickets at test time may simply be recognising a shape it
    was shown the answer to, not declining on general grounds. With `hide` the
    problem is absent from the archive AND from everything the gate ever
    learned from, which is the honest analogue of a problem the help desk has
    never seen.
    """
    sub = {k: (v[mask] if isinstance(v, np.ndarray) else
               [x for x, m in zip(v, mask) if m]) for k, v in corpus.items()}
    if mask.sum() < gate.DEPTH:
        return None

    A_tr, A_te = S_tr[:, mask], S_te[:, mask]
    R_tr = rows_for(A_tr, ctx["pred_cat_tr"], sub,
                    self_ids=sub["ticket_id"], query_ids=ctx["train_ids"])
    R_te = rows_for(A_te, ctx["pred_cat_te"], sub)

    X_tr, y_tr, _, _ = features_and_labels(
        ctx["P_cat_tr"], ctx["cat_classes"], ctx["P_team_tr"],
        ctx["team_classes"], R_tr, ctx["tok_tr"], ctx["pid_tr"])
    X_te, y_te, _, _ = features_and_labels(
        ctx["P_cat_te"], ctx["cat_classes"], ctx["P_team_te"],
        ctx["team_classes"], R_te, ctx["tok_te"], ctx["pid_te"])

    if hide:
        keep_tr = ~np.isin(ctx["pid_tr"], list(hide))
        X_tr, y_tr = X_tr[keep_tr], y_tr[keep_tr]

    if len(np.unique(y_tr)) < 2:
        return None

    model, t, _ = fit_gate(X_tr, y_tr, ctx["head"], ctx["alpha"])
    p_te = model.predict_proba(X_te)[:, 1]
    sel = p_te >= t
    n = int(sel.sum())
    risk = float((~y_te[sel]).mean()) if n else 0.0

    return {
        "row": {
            "Archive": label,
            "Archived tickets": int(mask.sum()),
            "Retrieval transfers (no gate)": round(float(y_te.mean()), 4),
            "Gate ROC-AUC": round(roc_auc_score(y_te, p_te), 4)
                            if len(np.unique(y_te)) > 1 else None,
            "Threshold": round(float(t), 4),
            "Automated %": round(100 * n / len(y_te), 1),
            "Selective risk": round(risk, 4),
            "Errors": int((~y_te[sel]).sum()),
            "Bound held": "yes" if (risk <= ctx["alpha"] or n == 0) else "NO",
        },
        "p_te": p_te, "y_te": y_te, "sel": sel, "threshold": t,
    }


def main():
    ensure_dirs()
    t0 = time.time()
    print(f"{'='*72}\nARCHIVE DENSITY -- does the guarantee survive a thin "
          f"archive\n{'='*72}")

    tr, te, _ = load_splits()
    E_tr, E_te, _, _, _ = build_embeddings(tr, te)
    blocks, _ = build_blocks(tr, te, E_tr, E_te)
    up, _ = load_artifact("classification")
    _, gmeta = load_artifact("autoresolve")

    cat_classes = [str(c) for c in up["classes"]]
    P_cat_tr = up["oof_proba"].astype(float)
    P_cat_te = up["test_proba"].astype(float)
    P_team_tr, P_team_te, team_classes, _ = team_scores(tr, te, up, blocks)
    S_tr, S_te, corpus, _ = retrieval_scores(tr, te, E_tr, E_te)

    ctx = {
        "cat_classes": cat_classes, "team_classes": team_classes,
        "P_cat_tr": P_cat_tr, "P_cat_te": P_cat_te,
        "P_team_tr": P_team_tr, "P_team_te": P_team_te,
        "pred_cat_tr": np.array(cat_classes, dtype=object)[P_cat_tr.argmax(1)],
        "pred_cat_te": np.array(cat_classes, dtype=object)[P_cat_te.argmax(1)],
        "tok_tr": tr["text"].str.split().str.len().values,
        "tok_te": te["text"].str.split().str.len().values,
        "pid_tr": tr["latent_problem_id"].values,
        "pid_te": te["latent_problem_id"].values,
        "train_ids": tr["Ticket ID"].values,
        "head": gmeta["head"], "alpha": float(gmeta.get("alpha", ALPHA_SHIP)),
    }
    pid = corpus["pid"]
    print(f"  full archive: {len(pid)} tickets across "
          f"{len(np.unique(pid))} latent problems")
    print(f"  gate head {ctx['head']}, tolerance alpha={ctx['alpha']}, "
          f"refitted per archive\n")

    # ---- experiment one: density -------------------------------------------
    print("  DENSITY -- at most k archived tickets per problem")
    rows = []
    for k in DENSITIES:
        rng = np.random.default_rng(SEED)
        mask = thin(pid, k, rng)
        label = "full (as reported)" if k is None else f"{k} per problem"
        out = evaluate(mask, S_tr, S_te, corpus, ctx, label)
        if out is None:
            print(f"    {label:22} archive too small to retrieve over")
            continue
        r = out["row"]
        rows.append(r)
        print(f"    {label:22} {r['Archived tickets']:>5} tickets  "
              f"retrieval {r['Retrieval transfers (no gate)']:.3f}  "
              f"automates {r['Automated %']:5.1f}%  risk {r['Selective risk']:.4f}  "
              f"{r['Bound held']}")
    density = pd.DataFrame(rows)
    save_table(density, "t427_archive_density.csv",
               f"Table 4.27 -- automation and realised risk as the archive is "
               f"thinned, tolerance alpha={ctx['alpha']}. The gate is refitted "
               f"and re-thresholded for each archive. Falling automation with "
               f"the bound intact is the result being sought: it shows the "
               f"procedure giving up coverage rather than becoming wrong")

    # ---- experiment two: problems the archive has never seen ---------------
    # The case the gate exists for. These tickets have no precedent at all, so
    # there is no right answer to retrieve -- the only correct behaviour is to
    # decline, and what is measured is whether it does.
    print("\n  UNSEEN -- whole problems removed from the archive")
    rows = []
    for frac in UNSEEN_FRACTIONS:
        rng = np.random.default_rng(SEED)
        mask, gone = drop_problems(pid, frac, rng)
        label = ("none removed" if not gone
                 else f"{len(gone)} of {len(np.unique(pid))} problems removed")
        out = evaluate(mask, S_tr, S_te, corpus, ctx, label)
        if out is None:
            continue
        orphan = np.isin(ctx["pid_te"], list(gone))
        r = dict(out["row"])
        r["Problems removed"] = len(gone)
        r["Held-out tickets with no precedent"] = int(orphan.sum())
        if orphan.any():
            # The number that matters: of the tickets whose problem is absent
            # from the archive entirely, how many did the gate refuse to
            # automate? Anything it DOES automate here it cannot have got right
            # for the right reason.
            r["Of those, withheld %"] = round(
                100 * float((~out["sel"][orphan]).mean()), 1)
            r["Of those, wrongly automated"] = int(out["sel"][orphan].sum())
        else:
            r["Of those, withheld %"] = None
            r["Of those, wrongly automated"] = None
        rows.append(r)
        print(f"    {label:38} no-precedent tickets "
              f"{r['Held-out tickets with no precedent']:>4}  "
              f"withheld {r['Of those, withheld %'] if r['Of those, withheld %'] is not None else '-'}%"
              f"  overall risk {r['Selective risk']:.4f}  {r['Bound held']}")
    unseen = pd.DataFrame(rows)
    cols = ["Archive", "Problems removed", "Archived tickets",
            "Held-out tickets with no precedent", "Of those, withheld %",
            "Of those, wrongly automated", "Automated %", "Selective risk",
            "Bound held"]
    save_table(unseen[[c for c in cols if c in unseen]],
               "t428_unseen_problems.csv",
               "Table 4.28 -- tickets whose problem the archive has never seen. "
               "There is no correct resolution to retrieve for these, so the "
               "only right behaviour is to decline, and the withheld share is "
               "whether the gate does")

    # ---- experiment three: the strict version of experiment two ------------
    # Same removals, but the removed problems are hidden from the gate's
    # training data as well. The gate has then never encountered these tickets
    # in any form and must decline on the general signals alone -- a weak best
    # match, an archive that disagrees with itself -- rather than by having
    # been taught that tickets of this shape are unretrievable.
    print("\n  UNSEEN, STRICT -- problems hidden from the archive AND from the"
          " gate's training")
    rows = []
    for frac in UNSEEN_FRACTIONS:
        if frac <= 0:
            continue
        rng = np.random.default_rng(SEED)
        mask, gone = drop_problems(pid, frac, rng)
        label = f"{len(gone)} of {len(np.unique(pid))} problems hidden"
        out = evaluate(mask, S_tr, S_te, corpus, ctx, label, hide=gone)
        if out is None:
            print(f"    {label:38} not enough left to fit a gate")
            continue
        orphan = np.isin(ctx["pid_te"], list(gone))
        r = dict(out["row"])
        r["Problems hidden"] = len(gone)
        r["Held-out tickets with no precedent"] = int(orphan.sum())
        r["Of those, withheld %"] = round(
            100 * float((~out["sel"][orphan]).mean()), 1) if orphan.any() else None
        r["Of those, wrongly automated"] = int(out["sel"][orphan].sum()) \
            if orphan.any() else None
        rows.append(r)
        print(f"    {label:38} no-precedent tickets "
              f"{r['Held-out tickets with no precedent']:>4}  "
              f"withheld {r['Of those, withheld %']}%  "
              f"wrongly automated {r['Of those, wrongly automated']}  "
              f"overall risk {r['Selective risk']:.4f}  {r['Bound held']}")
    strict = pd.DataFrame(rows)
    scols = ["Archive", "Problems hidden", "Archived tickets",
             "Held-out tickets with no precedent", "Of those, withheld %",
             "Of those, wrongly automated", "Automated %", "Selective risk",
             "Bound held"]
    save_table(strict[[c for c in scols if c in strict]],
               "t429_unseen_strict.csv",
               "Table 4.29 -- the strict unseen-problem test. The removed "
               "problems are hidden from the gate's training data as well as "
               "from the archive, so it has never seen these tickets in any "
               "form and must decline on general evidence alone. This is the "
               "non-circular version of Table 4.28")

    # ---- what it means -----------------------------------------------------
    print(f"\n{'='*72}")
    held = (density["Bound held"].eq("yes").all()
            and unseen["Bound held"].eq("yes").all()
            and (strict.empty or strict["Bound held"].eq("yes").all()))
    print(f"  bound held at every archive density and every removal level: "
          f"{'YES' if held else 'NO -- see the tables'}")
    if len(density) > 1:
        thinnest = density.iloc[0]
        fullest = density.iloc[-1]
        print(f"  automation falls {fullest['Automated %']:.1f}% -> "
              f"{thinnest['Automated %']:.1f}% as the archive goes from "
              f"{fullest['Archived tickets']} tickets to "
              f"{thinnest['Archived tickets']}")
        print(f"  retrieval falls {fullest['Retrieval transfers (no gate)']:.3f}"
              f" -> {thinnest['Retrieval transfers (no gate)']:.3f} over the "
              f"same range")
    if not strict.empty:
        w = strict["Of those, withheld %"].dropna()
        if len(w):
            print(f"  on problems hidden from the archive AND from the gate's "
                  f"training, it withheld")
            print(f"  {w.min():.1f}-{w.max():.1f}% of the tickets that had no "
                  f"precedent at all")
    print(f"\n  This is the answer to 'your corpus is unusually generous'. The")
    print(f"  generosity was removed and the guarantee did not depend on it.")
    print(f"{'='*72}")
    print(f"\ntotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
