"""
ARM A's auto-resolution gate -- the control B4 never had.

Why this exists
---------------
Table 4.7 compares the arms on three tasks and Arm A wins two of them:
classification by 2.3 points and routing by 2.0, with Arm B ahead only on
recommendation. The one thing Arm B does that Arm A cannot is close a ticket
without a person, and that is the finding Chapter Five leans on.

But B4's features are B1, B2 and B3's own outputs, so the gate is welded to the
cascade by construction. That makes the claim untestable as it stands: when
Arm B automates 83% of tickets inside a 5% error bound, nothing in Chapter Four
says whether that came from the cascade or merely from being the only arm with
a gate. A reviewer is entitled to ask, and the honest answer today is that we
do not know.

This module builds the missing control. Same target, same feature contract,
same fit/calibrate/test discipline, same Learn-then-Test threshold selection at
the same tolerances -- fed entirely by Arm A's own signals. Whatever separates
the two numbers is then attributable to the arms, because nothing else differs.

What is held constant
---------------------
    target          the leading retrieved resolution's latent problem id
                    matches the query's -- gate.leading() decides which
                    resolution is leading for both arms
    features        gate.FEATURES, all eighteen, same order, same code
    discipline      out-of-fold training scores, leave-one-out retrieval for
                    training queries, a fit/calibration split the gate never
                    sees, and a test split neither has touched
    procedure       isotonic calibration, head chosen by cross-validated AUC,
                    fixed-sequence Clopper-Pearson at 90% confidence with the
                    per-ticket floor at 1 - alpha

What differs, which is the whole point
--------------------------------------
    category        Arm A: five TF-IDF classifiers soft-voted
                    Arm B: k-NN over sentence embeddings + department context
    team            Arm A: the same five, soft-voted
                    Arm B: linear SVM + predicted-category context
    archive         Arm A: TF-IDF cosine, unfiltered
                    Arm B: hybrid semantic+lexical, category-filtered

A note on what a null result would mean. If Arm A's gate reaches a similar
automated share, that is not a disappointment -- it is the more interesting
finding, and it relocates the thesis's contribution from the cascade to the
gate. If it falls well short, the cascade earns the claim Chapter Five already
makes for it. Either way the chapter gets to say which, instead of assuming.

Run:  .venv/bin/python -m models.autoresolve.run_a
      (needs `make end2end` for the branch cache, and `make m4` to compare
       against; the first run fits fifty cross-validated branches and takes
       roughly an hour, then caches)
Outputs:
    results/artifacts/autoresolve_arm_a.npz
    results/tables/t432_armA_gate_heads.csv   which signals carry Arm A's decision
    results/tables/t433_armA_risk_control.csv the guarantee, Arm A
    results/tables/t434_gate_arm_comparison.csv  A against B, per tolerance
    results/tables/t435_armA_vote_ablation.csv   does the vote margin add anything
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from models.end_to_end.run import make_vectorizer
from shared import gate
from shared.artifacts import save_artifact
from shared.data import load_splits
from shared.metrics import save_table
from shared.paths import SEED, TABLES, ensure_dirs

from .arm_a import (VOTE_FEATURES, b3_floor_quantile, branch_probabilities,
                    retrieval, vote_features)
from .pipeline import features_and_labels, rows_for
from .run import (ALPHA_GRID, ALPHA_SHIP, COST_AUTO, COST_CONFIRM,
                  COST_TRIAGE, DELTA, HEURISTIC, select_head)


def _as_matrix(X, extras):
    """gate.FEATURES columns, then Arm A's vote columns."""
    return np.hstack([X, np.column_stack(extras)])


def oracle_similarity(sim, ok, budget, min_select=20):
    """
    The most permissive similarity cut-off whose risk is within budget, chosen
    WITH the labels in hand.

    Identical in form to the function of the same name in run.py, and
    deliberately unfair in the same way: it sees the answers it is scored
    against, which no deployable rule could. It is the comparison that settles
    whether Arm A's automated share is a property of the gate or an accident of
    where the per-ticket floor happened to land -- a floor-free baseline, on
    the arm's own similarity scale, so nothing is copied between scales.
    """
    best = 0.0
    for t in np.unique(np.round(sim, 4)):
        m = sim >= t
        if m.sum() >= min_select and float((~ok[m]).mean()) <= budget:
            best = max(best, float(m.mean()))
    return best


def precedent_floor(sim_cal, quantile):
    """
    Arm A's "is there any precedent at all" line.

    Placed at the same position in Arm A's similarity distribution that B3's
    0.50 occupies in its own -- see b3_floor_quantile() for why a position
    rather than the number itself. Taken from the CALIBRATION split, never
    from test.

    The consequence, stated rather than buried: the two arms' escalate tiers
    are then the same size by construction, so their SHARES are not evidence
    of anything. What the tiers can be compared on is what is inside them --
    how often retrieval would have been right among the tickets each arm set
    aside.
    """
    return float(np.quantile(np.asarray(sim_cal), quantile))


def main():
    ensure_dirs()
    t_start = time.time()
    tr, te, _ = load_splits()

    print(f"{'='*72}\nARM A auto-resolution gate -- the control for B4\n{'='*72}")
    print(f"train={len(tr)}  test={len(te)}  tolerance alpha={ALPHA_SHIP} "
          f"at {int((1-DELTA)*100)}% confidence")

    # ---- Arm A's representation, fitted once and shared by both labels -----
    vec = make_vectorizer()
    Xtr = vec.fit_transform(tr["text"])
    Xte = vec.transform(te["text"])
    print(f"\n  shared TF-IDF: {Xtr.shape[1]} features")

    cat_classes = sorted(pd.unique(np.concatenate([tr["Category"].values,
                                                   te["Category"].values])))
    team_classes = sorted(pd.unique(np.concatenate([tr["Assigned Team"].values,
                                                    te["Assigned Team"].values])))

    print("\n  what the five branches said about the category:")
    P_cat_tr, P_cat_te, V_cat_tr, V_cat_te, names = branch_probabilities(
        tr, te, Xtr, Xte, "Category", cat_classes)
    print("\n  what the five branches said about the team:")
    P_team_tr, P_team_te, V_team_tr, V_team_te, _ = branch_probabilities(
        tr, te, Xtr, Xte, "Assigned Team", team_classes)

    # ---- Arm A's archive ---------------------------------------------------
    print("\n  ranking Arm A's archive (training queries masked out of their own):")
    S_tr, S_te, corpus = retrieval(tr, te)
    R_tr = rows_for(S_tr, None, corpus,
                    self_ids=corpus["ticket_id"], query_ids=tr["Ticket ID"].values)
    R_te = rows_for(S_te, None, corpus)

    own = {tid: i for i, tid in enumerate(corpus["ticket_id"])}
    leaked = sum(1 for q, r in zip(tr["Ticket ID"].values, R_tr)
                 if str(q) in own and any(m["index"] == own[str(q)] for m in r))
    print(f"    archive={len(corpus['pid'])} resolved tickets, "
          f"self-retrievals: {leaked} ({'ok' if leaked == 0 else 'LEAKING'})")
    if leaked:
        raise SystemExit("self-retrieval leaked into Arm A's gate features")

    # ---- the same features, the same label ---------------------------------
    tok_tr = tr["text"].str.split().str.len().values
    tok_te = te["text"].str.split().str.len().values
    X_tr, y_tr, _, _ = features_and_labels(P_cat_tr, cat_classes, P_team_tr,
                                           team_classes, R_tr, tok_tr,
                                           tr["latent_problem_id"].values)
    X_te, y_te, applied_te, _ = features_and_labels(
        P_cat_te, cat_classes, P_team_te, team_classes, R_te, tok_te,
        te["latent_problem_id"].values)

    print(f"\n  gate training set: {X_tr.shape[0]} x {X_tr.shape[1]} features")
    print(f"    Arm A's archive transfers on {y_tr.mean():.4f} of training and "
          f"{y_te.mean():.4f} of held-out tickets")
    print(f"    so automating everything would be wrong "
          f"{100*(1-y_te.mean()):.1f}% of the time")

    # ---- fit / calibration split, as B4 ------------------------------------
    i_fit, i_cal = train_test_split(np.arange(len(y_tr)), test_size=0.30,
                                    random_state=SEED, stratify=y_tr)
    print(f"\n  fitting on {len(i_fit)}, calibrating thresholds on {len(i_cal)}")

    head_rows = []
    print("\n  gate head selection (cross-validated on the fitting split):")
    head_name, est = select_head(X_tr[i_fit], y_tr[i_fit], head_rows)
    save_table(pd.DataFrame(head_rows), "t432_armA_gate_heads.csv",
               "Table 4.32 -- Arm A auto-resolution gate: head selection")

    print("\n  fitting and calibrating (isotonic, internal 5-fold):")
    model = CalibratedClassifierCV(est, method="isotonic", cv=5)
    model.fit(X_tr[i_fit], y_tr[i_fit])
    p_cal = model.predict_proba(X_tr[i_cal])[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]
    sim_te = X_te[:, gate.FEATURES.index("sim_top")]

    auc = roc_auc_score(y_te, p_te)
    print(f"    held-out ROC-AUC={auc:.4f}  ECE={gate.ece(y_te, p_te):.4f}  "
          f"Brier={gate.brier(y_te, p_te):.4f}")

    # ---- the guarantee, tolerance by tolerance -----------------------------
    print("\n  risk control (threshold chosen on calibration, applied to held-out):")
    ctrl, ship = [], None
    for a in ALPHA_GRID:
        t, diag = gate.select_threshold(p_cal, y_tr[i_cal], a, DELTA, floor=1 - a)
        sel = p_te >= t
        n = int(sel.sum())
        risk = float((~y_te[sel]).mean()) if n else 0.0
        ctrl.append({
            "Tolerance alpha": a,
            "Threshold": round(t, 4),
            "Calibration coverage": diag["coverage"],
            "Calibration risk bound": diag["risk_upper_bound"],
            "Automated %": round(100 * n / len(y_te), 1),
            "Selective risk (held-out)": round(risk, 4),
            "Errors": int((~y_te[sel]).sum()),
            "Within tolerance": "yes" if (risk <= a or n == 0) else "NO",
        })
        print(f"    alpha={a:<5} threshold={t:.4f}  automated "
              f"{100*n/len(y_te):5.1f}%  realised risk {risk:.4f}")
        if abs(a - ALPHA_SHIP) < 1e-9:
            ship = (t, sel, risk)
    save_table(pd.DataFrame(ctrl), "t433_armA_risk_control.csv",
               f"Table 4.33 -- Arm A risk-controlled automation, fixed-sequence "
               f"Clopper-Pearson at {int((1-DELTA)*100)}% confidence")

    if ship is None:
        raise SystemExit(f"alpha {ALPHA_SHIP} is not in ALPHA_GRID {ALPHA_GRID}")
    t_ship_a, sel_ship, risk_ship = ship

    # ---- against Arm B, which is the question ------------------------------
    b_path = os.path.join(TABLES, "t423_risk_control.csv")
    if os.path.exists(b_path):
        B = pd.read_csv(b_path).set_index("Tolerance alpha")
        comp = []
        for row in ctrl:
            a = row["Tolerance alpha"]
            if a not in B.index:
                continue
            b = B.loc[a]
            comp.append({
                "Tolerance alpha": a,
                "Arm A automated %": row["Automated %"],
                "Arm A selective risk": row["Selective risk (held-out)"],
                "Arm A within tolerance": row["Within tolerance"],
                "Arm B automated %": b["Automated %"],
                "Arm B selective risk": b["Selective risk (held-out)"],
                "Arm B within tolerance": b["Within tolerance"],
                "Δ automated (B−A) pp": round(float(b["Automated %"])
                                              - row["Automated %"], 1),
            })
        save_table(pd.DataFrame(comp), "t434_gate_arm_comparison.csv",
                   "Table 4.34 -- auto-resolution with the same gate on each arm: "
                   "what the cascade is worth once both arms have one")
    else:
        print("\n  (no t423 yet -- run `make m4` to get the Arm B comparison)")

    # ---- is 82.6% the gate, or where the floor landed? ---------------------
    # This is the comparison that makes Arm A's number mean the same thing as
    # Arm B's. Three alternatives, all on Arm A's own similarity scale so that
    # nothing is carried across from the cascade's blend:
    #   the constant in the code, an oracle-tuned cut-off, and the gate with
    #   its per-ticket floor removed.
    sim_cal = X_tr[i_cal][:, gate.FEATURES.index("sim_top")]
    heur = sim_te >= HEURISTIC
    heur_risk = float((~y_te[heur]).mean()) if heur.any() else 0.0
    oracle_share = oracle_similarity(sim_te, y_te, ALPHA_SHIP)

    t_agg, _ = gate.select_threshold(p_cal, y_tr[i_cal], ALPHA_SHIP, DELTA)
    sel_agg = p_te >= t_agg
    risk_agg = float((~y_te[sel_agg]).mean()) if sel_agg.any() else 0.0

    rng = np.random.default_rng(SEED)
    d_share = []
    for _ in range(1000):
        idx = rng.integers(0, len(y_te), len(y_te))
        d_share.append(float((p_te[idx] >= t_ship_a).mean())
                       - oracle_similarity(sim_te[idx], y_te[idx], ALPHA_SHIP))
    lo, hi = np.percentile(d_share, [2.5, 97.5])
    gain_pp = round(100 * float(np.mean(d_share)), 1)
    print(f"\n  Arm A gate minus oracle similarity: {gain_pp:+.1f} pp  "
          f"95% CI [{100*lo:+.1f}, {100*hi:+.1f}]")

    save_table(pd.DataFrame([
        {"Policy": f"Similarity >= {HEURISTIC} (the constant B3 ships, on Arm A's scale)",
         "Automated %": round(100 * heur.mean(), 1),
         "Selective risk": round(heur_risk, 4),
         "Threshold chosen": "by inspection, and on a different scale -- indicative only",
         "Risk guaranteed": "no"},
        {"Policy": f"Best similarity threshold within alpha={ALPHA_SHIP} (oracle)",
         "Automated %": round(100 * oracle_share, 1),
         "Selective risk": f"<= {ALPHA_SHIP} by construction",
         "Threshold chosen": "with the held-out labels -- not deployable",
         "Risk guaranteed": "no"},
        {"Policy": f"Gate, aggregate bound only (threshold {t_agg:.4f})",
         "Automated %": round(100 * sel_agg.mean(), 1),
         "Selective risk": round(risk_agg, 4),
         "Threshold chosen": "on a calibration split",
         "Risk guaranteed": "in aggregate only -- individual tickets may be "
                            "below tolerance"},
        {"Policy": f"Gate, shipped: aggregate + per-ticket floor "
                   f"(threshold {t_ship_a:.4f})",
         "Automated %": round(100 * sel_ship.mean(), 1),
         "Selective risk": round(risk_ship, 4),
         "Threshold chosen": "on a calibration split, before seeing held-out data",
         "Risk guaranteed": f"yes -- aggregate bounded at {ALPHA_SHIP} with "
                            f"{int((1-DELTA)*100)}% confidence, AND every "
                            f"automated ticket at or above "
                            f"{100*(1-ALPHA_SHIP):.0f}% individually"},
    ]), "t436_armA_policy_comparison.csv",
        f"Table 4.36 -- Arm A: what the gate is worth against the alternatives. "
        f"Gate minus oracle similarity {gain_pp:+.1f} pp, 95% CI "
        f"[{100*lo:+.1f}, {100*hi:+.1f}] -- the mirror of the Arm B comparison, "
        f"so the two arms' automated shares can be read against each other")

    # ---- the three-way workload split --------------------------------------
    q = b3_floor_quantile(tr, te)
    strong_a = precedent_floor(sim_cal, q)
    auto = p_te >= t_ship_a
    suggest = (~auto) & (sim_te >= strong_a)
    escalate = ~(auto | suggest)
    print(f"  Arm A precedent floor at similarity {strong_a:.4f} -- the "
          f"{100*q:.2f}th percentile, where B3's 0.50 sits in its own scale")
    rate = lambda m: round(100 * float(y_te[m].mean()), 1) if m.any() else None
    save_table(pd.DataFrame([
        {"Action": f"Auto-resolve (p >= {t_ship_a:.4f})",
         "Tickets": int(auto.sum()), "Share %": round(100 * auto.mean(), 1),
         "Retrieval would have been right %": rate(auto),
         "Human effort each": COST_AUTO,
         "Why": "the archive's answer is reliable at the chosen tolerance"},
        {"Action": f"Suggest, human confirms (similarity >= {strong_a:.4f})",
         "Tickets": int(suggest.sum()), "Share %": round(100 * suggest.mean(), 1),
         "Retrieval would have been right %": rate(suggest),
         "Human effort each": COST_CONFIRM,
         "Why": "likely right, but not inside the tolerance for acting alone"},
        {"Action": "Escalate to a human",
         "Tickets": int(escalate.sum()), "Share %": round(100 * escalate.mean(), 1),
         "Retrieval would have been right %": rate(escalate),
         "Human effort each": COST_TRIAGE,
         "Why": "the branches disagree or the archive has no precedent"},
    ]), "t437_armA_policy.csv",
        f"Table 4.37 -- Arm A's three-way policy on the held-out split. Human "
        f"effort {(COST_AUTO*auto.sum() + COST_CONFIRM*suggest.sum() + COST_TRIAGE*escalate.sum())/len(y_te):.3f} "
        f"of the all-manual baseline. The top tier is the gate's and is directly "
        f"comparable with Table 4.24. The lower two are split at the same "
        f"position in Arm A's similarity distribution that B3's 0.50 occupies "
        f"in its own, so their SIZES are matched by construction and are not "
        f"evidence of anything; what is comparable is how often retrieval "
        f"would have been right INSIDE each tier")

    # ---- does Arm A's own explanation signal add anything? -----------------
    print("\n  ablation: Arm A's branch agreement on top of the shared contract")
    a_cat, m_cat = vote_features(V_cat_tr, P_cat_tr)
    a_team, m_team = vote_features(V_team_tr, P_team_tr)
    a_cat_te, m_cat_te = vote_features(V_cat_te, P_cat_te)
    a_team_te, m_team_te = vote_features(V_team_te, P_team_te)
    Xv_tr = _as_matrix(X_tr, [a_cat, m_cat, a_team, m_team])
    Xv_te = _as_matrix(X_te, [a_cat_te, m_cat_te, a_team_te, m_team_te])

    # The head is held fixed at the one selected above. Re-selecting it per
    # feature set would let the ablation change two things at once, and the
    # question is only whether the extra columns carry information.
    abl = []
    for label, A_tr, A_te in (("gate.FEATURES only", X_tr, X_te),
                              ("+ branch agreement (Arm A only)", Xv_tr, Xv_te)):
        m = CalibratedClassifierCV(clone(est), method="isotonic", cv=5)
        m.fit(A_tr[i_fit], y_tr[i_fit])
        pc = m.predict_proba(A_tr[i_cal])[:, 1]
        pt = m.predict_proba(A_te)[:, 1]
        t, _ = gate.select_threshold(pc, y_tr[i_cal], ALPHA_SHIP, DELTA,
                                     floor=1 - ALPHA_SHIP)
        sel = pt >= t
        n = int(sel.sum())
        abl.append({
            "Feature set": label,
            "Features": A_tr.shape[1],
            "ROC-AUC": round(roc_auc_score(y_te, pt), 4),
            "AURC": gate.risk_coverage(pt, y_te)[1],
            f"Automated % at alpha={ALPHA_SHIP}": round(100 * n / len(y_te), 1),
            "Selective risk": round(float((~y_te[sel]).mean()) if n else 0.0, 4),
        })
    save_table(pd.DataFrame(abl), "t435_armA_vote_ablation.csv",
               "Table 4.35 -- does Arm A's branch agreement carry information "
               "the shared contract does not already hold")

    save_artifact("autoresolve_arm_a",
                  meta={"arm": "A", "head": head_name, "threshold": float(t_ship_a),
                        "alpha": ALPHA_SHIP, "delta": DELTA,
                        "roc_auc": round(auc, 4),
                        "ece": round(gate.ece(y_te, p_te), 4),
                        "automated_share": round(float(sel_ship.mean()), 4),
                        "selective_risk": round(risk_ship, 4),
                        "transfer_base_rate": round(float(y_te.mean()), 4),
                        "heuristic_share": round(float(heur.mean()), 4),
                        "oracle_similarity_share": round(oracle_share, 4),
                        "gain_over_oracle_pp": gain_pp,
                        "aggregate_only_share": round(float(sel_agg.mean()), 4),
                        "aggregate_only_risk": round(risk_agg, 4),
                        "precedent_floor": round(strong_a, 4),
                        "precedent_floor_quantile": round(q, 4),
                        "aurc_similarity": gate.risk_coverage(sim_te, y_te)[1],
                        "retrieval": "TF-IDF cosine, unfiltered",
                        "branches": list(names)},
                  p_test=p_te, y_test=y_te, selected=sel_ship,
                  applied=applied_te, similarity=sim_te)

    print(f"\ntotal runtime: {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
