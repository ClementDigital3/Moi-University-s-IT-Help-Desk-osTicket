"""
Building the gate's feature matrix for a whole split.

This is the part of B4 that both the evaluation and the export need, and it is
here so there is one copy. Serving does not use it: a live ticket arrives with
B1, B2 and B3 already scored by their own predictors, so predict.py assembles
its single feature vector from those three results through gate.build() --
the same function this module calls per row. gate.build() is the contract; this
is the bulk path to it.
"""
import os

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import cross_val_predict

from shared import gate
from shared.context import assemble
from shared.paths import CV, RESULTS

DEPLOY = os.path.join(RESULTS, "deploy")


def need(path, what):
    if not os.path.exists(path):
        raise SystemExit(f"missing {what}: {path}\nrun:  make export")
    return path


def team_scores(tr, te, up, blocks):
    """
    B2's team distribution for every training and held-out ticket.

    Training rows get out-of-fold scores. The deployed head is a linear SVM,
    whose decision_function gives margins rather than probabilities; they are
    softmaxed by the same routine serving uses, so the gate sees at training
    time the exact numbers it will see live. A margin softmaxed is a ranking,
    not a belief -- which is one of the reasons the gate has to be calibrated
    rather than trusted.
    """
    b = joblib.load(need(os.path.join(DEPLOY, "routing.joblib"), "B2 bundle"))
    blocks = dict(blocks)
    blocks["cat"] = (b["fitter"].apply_extra("cat", up["oof_proba"].astype(float)),
                     b["fitter"].apply_extra("cat", up["test_proba"].astype(float)))
    X_tr, X_te = assemble(blocks, b["keys"], b["alpha"])
    classes = list(b["classes"])
    model, y = b["model"], tr["Assigned Team"].values

    if hasattr(model, "predict_proba"):
        oof = cross_val_predict(model, X_tr, y, cv=CV, method="predict_proba", n_jobs=-1)
        test = model.predict_proba(X_te)
        order = list(getattr(model, "classes_", classes))
    else:
        oof = gate.softmax_rows(
            cross_val_predict(model, X_tr, y, cv=CV, method="decision_function",
                              n_jobs=-1))
        test = gate.softmax_rows(np.atleast_2d(model.decision_function(X_te)))
        order = list(getattr(model, "classes_", classes))

    # Widen both to the canonical class order, as class_scores() does per row.
    def widen(P, src):
        idx = {c: i for i, c in enumerate(src)}
        out = np.zeros((P.shape[0], len(classes)))
        for j, c in enumerate(classes):
            if c in idx:
                out[:, j] = P[:, idx[c]]
        return out

    fold_src = list(np.unique(y))
    return widen(oof, fold_src), widen(test, order), classes, b


def retrieval_scores(tr, te, E_tr, E_te):
    """
    B3's similarity of every ticket to every resolved training ticket.

    The blend weight, the lexical channel and the corpus are taken from the
    deployed bundle rather than refitted, so these are the similarities the
    prototype actually computes.
    """
    rec = joblib.load(need(os.path.join(DEPLOY, "recommendation.joblib"), "B3 bundle"))
    recs = rec["records"]
    w = rec["blend_w"]

    keep = tr["res_clean"].fillna("").str.strip().values != ""
    corpus = tr[keep].reset_index(drop=True)
    if len(corpus) != len(recs):
        raise SystemExit("the B3 bundle's corpus does not match this split -- "
                         "re-run `make export` after `make prep`")

    C_lex = rec["lex_matrix"]
    # Vectors are unit-norm, so the dot product IS the cosine.
    S_tr = w * (E_tr @ rec["embeddings"].T) \
        + (1 - w) * cosine_similarity(rec["lex_vectorizer"].transform(tr["text"]), C_lex)
    S_te = w * (E_te @ rec["embeddings"].T) \
        + (1 - w) * cosine_similarity(rec["lex_vectorizer"].transform(te["text"]), C_lex)

    meta = {
        "pid": corpus["latent_problem_id"].values,
        "category": np.array([r["Category"] for r in recs], dtype=object),
        "team": np.array([r["Assigned Team"] for r in recs], dtype=object),
        "resolution": [r["Resolution Notes"] for r in recs],
        "ticket_id": np.array([str(r["Ticket ID"]) for r in recs], dtype=object),
        "subject": [r["Subject"] for r in recs],
    }
    return S_tr, S_te, meta, rec


def rows_for(S, pred_cat, corpus, self_ids=None, query_ids=None):
    """
    Per ticket: the top-DEPTH archived tickets, as the prototype would rank them.

    `self_ids` masks a query out of its own retrieval -- mandatory for training
    rows, which sit in B3's corpus. Category filtering follows the deployed
    predictor: applied only when the predicted category leaves at least DEPTH
    candidates, otherwise the whole archive is ranked.
    """
    out = []
    cat = corpus["category"]
    for i in range(S.shape[0]):
        s = S[i].copy()
        if self_ids is not None:
            s[self_ids == str(query_ids[i])] = -np.inf
        if pred_cat is not None:
            m = cat == pred_cat[i]
            if m.sum() >= gate.DEPTH:
                s = np.where(m, s, -np.inf)
        top = [int(j) for j in np.argsort(-s)[:gate.DEPTH] if np.isfinite(s[j])]
        ids = gate.fix_ids([corpus["resolution"][j] for j in top])
        out.append([{"sim": float(s[j]), "category": cat[j],
                     "team": corpus["team"][j], "fix": ids[n],
                     "pid": corpus["pid"][j], "index": j}
                    for n, j in enumerate(top)])
    return out


def features_and_labels(cat_proba, cat_classes, team_proba, team_classes,
                        retrieved, tokens, true_pid):
    """
    Gate features, the correctness label, and what would have been applied.

    The label asks one question: if this system had closed the ticket by itself
    with the leading resolution, would that have been right? Right means the
    archived ticket carrying that resolution shares the query's latent problem,
    so the same fix applies. Both the label and the features route through
    gate.leading(), so they cannot disagree about which resolution is leading.
    """
    rows, y, applied = [], [], []
    cat_classes = np.asarray(cat_classes, dtype=object)
    team_classes = np.asarray(team_classes, dtype=object)
    for i, r in enumerate(retrieved):
        cl = cat_classes[int(np.argmax(cat_proba[i]))]
        tl = team_classes[int(np.argmax(team_proba[i]))]
        rows.append(gate.build(cat_proba[i], cl, team_proba[i], tl, r, tokens[i]))
        head, _ = gate.leading(r)
        y.append(bool(head is not None and head["pid"] == true_pid[i]))
        applied.append(head["index"] if head is not None else -1)
    return gate.matrix(rows), np.array(y), np.array(applied), rows


