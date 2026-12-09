"""
Persist Arm B model B4 for serving.

Refits the gate and re-derives its thresholds under the same discipline the
evaluation used, which is the only way the shipped threshold means what Table
4.23 says it means:

    fitted and calibrated  on the FIT part of the training split
    thresholded            on the CALIBRATION part, which the fit never saw
    never touched here     the held-out split

The head is not re-selected. Table 4.20 chose it, and choosing again at export
time -- possibly differently -- would deploy a model the thesis does not
report. The name is read from the artifact.

Also stored is the reference population: the mean and standard deviation of
each feature over the calibration tickets that were auto-resolved and were
right. That is what predict.py compares a live ticket against in order to say
WHY it is holding one back, rather than declining in silence.

Run:  make m4-export
Out:  results/deploy/autoresolve.joblib
"""
import os, time
import numpy as np
import joblib
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split

from shared import gate
from shared.paths import ROOT, SEED, ensure_dirs
from shared.data import load_splits
from shared.encoders import build_embeddings
from shared.context import build_blocks
from shared.artifacts import load_artifact
from .pipeline import (DEPLOY, features_and_labels, retrieval_scores, rows_for,
                       team_scores)
from .run import ALPHA_SHIP, DELTA, heads

BUNDLE = os.path.join(DEPLOY, "autoresolve.joblib")


def main():
    ensure_dirs(); os.makedirs(DEPLOY, exist_ok=True)
    t0 = time.time()
    _, meta = load_artifact("autoresolve")
    head_name = meta["head"]
    alpha = float(meta.get("alpha", ALPHA_SHIP))
    print(f"deploying B4: {head_name} gate · alpha={alpha} · "
          f"{int((1-DELTA)*100)}% confidence")

    tr, te, _ = load_splits()
    E_tr, E_te, enc_name, _, _ = build_embeddings(tr, te)
    blocks, _ = build_blocks(tr, te, E_tr, E_te)
    up, _ = load_artifact("classification")

    cat_classes = [str(c) for c in up["classes"]]
    P_cat = up["oof_proba"].astype(float)
    P_team, _, team_classes, b2 = team_scores(tr, te, up, blocks)
    S_tr, _, corpus, b3 = retrieval_scores(tr, te, E_tr, E_te)

    pred_cat = np.array(cat_classes, dtype=object)[P_cat.argmax(1)]
    R = rows_for(S_tr, pred_cat, corpus, self_ids=corpus["ticket_id"],
                 query_ids=tr["Ticket ID"].values)
    tokens = tr["text"].str.split().str.len().values
    X, y, _, _ = features_and_labels(P_cat, cat_classes, P_team, team_classes,
                                     R, tokens, tr["latent_problem_id"].values)
    print(f"  {X.shape[0]} training tickets, {X.shape[1]} features, "
          f"the archive's answer transfers on {y.mean():.4f} of them")

    i_fit, i_cal = train_test_split(np.arange(len(y)), test_size=0.30,
                                    random_state=SEED, stratify=y)
    est = dict(heads())[head_name]
    model = CalibratedClassifierCV(clone(est), method="isotonic", cv=5)
    model.fit(X[i_fit], y[i_fit])

    p_cal = model.predict_proba(X[i_cal])[:, 1]
    t_auto, diag = gate.select_threshold(p_cal, y[i_cal], alpha, DELTA,
                                        floor=1 - alpha)
    print(f"  threshold {t_auto:.4f}: on calibration it covers "
          f"{100*diag['coverage']:.1f}% at a risk bound of "
          f"{diag['risk_upper_bound']}")

    # The population a withheld ticket is explained against.
    good = (p_cal >= t_auto) & y[i_cal]
    ref = X[i_cal][good] if good.sum() >= 30 else X[i_cal][y[i_cal]]
    print(f"  reference population for explanations: {len(ref)} tickets "
          f"that were auto-resolved and were right")

    joblib.dump({
        "model": model, "features": list(gate.FEATURES),
        "threshold": float(t_auto), "strong_match": float(b3["strong_match"]),
        "alpha": alpha, "delta": DELTA,
        "reference": {"mean": ref.mean(0).tolist(), "sd": ref.std(0).tolist()},
        "head": head_name, "encoder": enc_name,
        "category_classes": cat_classes, "team_classes": list(team_classes),
        "calibration": {"coverage": diag["coverage"],
                        "risk_upper_bound": diag["risk_upper_bound"],
                        "selected": diag["selected"], "errors": diag["errors"]},
        # what the evaluation measured, so the interface can state it honestly
        "automated_share": meta.get("automated_share"),
        "selective_risk": meta.get("selective_risk"),
        "transfer_base_rate": meta.get("transfer_base_rate"),
        "roc_auc": meta.get("roc_auc"), "ece": meta.get("ece"),
        "brier": meta.get("brier"),
        "aurc_gate": meta.get("aurc_gate"),
        "aurc_similarity": meta.get("aurc_similarity"),
        "heuristic_share": meta.get("heuristic_share"),
        "oracle_similarity_share": meta.get("oracle_similarity_share"),
        "gain_over_oracle_pp": meta.get("gain_over_oracle_pp"),
        "effort_vs_manual": meta.get("effort_vs_manual"),
    }, BUNDLE, compress=3)
    print(f"  -> {os.path.relpath(BUNDLE, ROOT)} "
          f"({os.path.getsize(BUNDLE)/1e6:.1f} MB, {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
