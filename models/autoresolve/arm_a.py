"""
ARM A's side of the auto-resolution question.

B4 is built out of B1, B2 and B3's outputs, so it cannot be run against Arm A
without first asking what Arm A publishes. This module answers that, and it
answers it by importing Arm A's own definitions rather than restating them:
the vectoriser, the five base models and the vote come from
models.end_to_end.run, so if that file changes, this follows. A second copy of
the end-to-end model that had quietly drifted would make the comparison
meaningless in a way no test would catch.

What Arm A publishes, per ticket:

    category    five TF-IDF classifiers, soft-voted
    team        the same five, fitted to the other label, soft-voted
    archive     TF-IDF cosine retrieval over resolved training tickets
    agreement   how many of the five branches voted with the winner

The first three map onto exactly the signals B4 reads, which is what lets the
two gates share one feature contract. The fourth is Arm A's alone -- Table 4.16
lists vote margin as this model's only means of explaining itself -- and it is
offered separately so the comparison is not quietly handed an extra feature.

Soft vote for both tasks, including routing, where Table 4.3 picked the
majority vote as the better classifier. The gate does not want the best label,
it wants a distribution to take a margin and an entropy from, and a majority
vote over five branches gives a six-point histogram whose entropy is mostly an
artefact of there being five voters. The branch agreement that the majority
vote embodies is kept -- as a feature, in vote_features(), where it can be
measured rather than smuggled in through an entropy.

Cost. Out-of-fold probabilities for five branches on two labels is fifty fits,
and XGBoost alone takes four minutes each, so a first run costs the better part
of an hour. Everything is cached under results/cache/; delete oof_arm_a_*.npz
to force a refit.
"""
import json
import os

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import cross_val_predict

from models.end_to_end.run import base_models, combine, make_vectorizer
from shared.paths import CACHE, CV

# How many branches vote. Read from Arm A rather than written down, so adding a
# sixth classifier there does not silently leave this file dividing by five.
N_BRANCHES = len(base_models(2))

# Arm A's own account of its uncertainty. Kept out of gate.FEATURES because
# that list is the serving contract for the deployed B4 bundle and must not
# move; these are appended for the ablation only.
VOTE_FEATURES = ["vote_cat_agree", "vote_cat_margin",
                 "vote_team_agree", "vote_team_margin"]


def _tuned(ycol, n_classes):
    """
    The five branches with the hyperparameters Arm A already chose.

    Re-running the grid search inside every cross-validation fold would be the
    stricter thing to do and would cost five grid searches per branch. Arm B
    does not do it either -- B1's out-of-fold probabilities and B2's
    cross-validated team scores both run over heads whose parameters were
    selected on the whole training split. The optimism is real, small, and
    identical on both sides, which is the condition for the comparison to be
    fair. Stated here so it is not discovered later.
    """
    meta_f = os.path.join(CACHE, f"meta_{ycol.replace(' ', '_')}.json")
    metas = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
    out = []
    for name, est, grid in base_models(n_classes):
        params = (metas.get(name) or {}).get("params")
        if grid and isinstance(params, str) and params.startswith("{"):
            est.set_params(**json.loads(params))
        out.append((name, est))
    return out


def branch_probabilities(tr, te, Xtr, Xte, ycol, classes):
    """
    Out-of-fold probabilities on train, held-out probabilities on test, per
    branch -- then the soft vote over them.

    Out-of-fold for the same reason B4 insists on it: a gate trained on scores
    the classifier produced for tickets it had already fitted would read a
    confidence it will never see live, and would automate on the strength of
    it. The test columns come from fitting on the whole training split, which
    is what the deployed model does.

    Returns (P_oof, P_test, V_oof, V_test, names) where the V arrays hold each
    branch's argmax, for the agreement features.
    """
    code = {c: i for i, c in enumerate(classes)}
    y = np.array([code[v] for v in tr[ycol].values])
    if len(np.unique(y)) != len(classes):
        raise SystemExit(
            f"{ycol}: the training split is missing a class, so an out-of-fold "
            "column would mean a different label than a test column")

    cache_f = os.path.join(CACHE, f"oof_arm_a_{ycol.replace(' ', '_')}.npz")
    if os.path.exists(cache_f):
        z = np.load(cache_f, allow_pickle=True)
        names = list(z["__names__"])
        print(f"    [cache] {ycol}: {len(names)} branches, no refitting")
        return (z["oof"], z["test"], z["v_oof"], z["v_test"], names)

    names, oof, test = [], [], []
    for name, est in _tuned(ycol, len(classes)):
        n_jobs = 1 if name == "XGBoost" else -1      # XGBoost parallelises inside
        P = cross_val_predict(est, Xtr, y, cv=CV, method="predict_proba",
                              n_jobs=n_jobs)
        est.fit(Xtr, y)
        Q = np.zeros((Xte.shape[0], len(classes)))
        Q[:, np.asarray(est.classes_, dtype=int)] = est.predict_proba(Xte)
        names.append(name)
        oof.append(P)
        test.append(Q)
        agree = (P.argmax(1) == y).mean()
        print(f"    out-of-fold {name:26s} agreement={agree:.4f}", flush=True)

    V_oof = np.stack([p.argmax(1) for p in oof])
    V_test = np.stack([q.argmax(1) for q in test])
    P_oof, P_test = combine(oof), combine(test)

    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(cache_f, oof=P_oof, test=P_test, v_oof=V_oof,
                        v_test=V_test, __names__=np.array(names, dtype=object))
    return P_oof, P_test, V_oof, V_test, names


def vote_features(V, P):
    """
    Arm A's explanation signal as two numbers per task.

    `agree` is the share of branches that voted for the answer the soft vote
    actually returns -- not for the plurality winner among the branches, which
    can differ. It is the soft vote that acts, so it is the soft vote the
    branches have to be measured against.

    `margin` is that share minus the runner-up's, which separates "four of five
    agreed and the fifth was alone" from "three agreed and two formed a bloc".
    """
    winner = P.argmax(1)
    n, k = V.shape[1], V.shape[0]
    agree = np.zeros(n)
    margin = np.zeros(n)
    for i in range(n):
        counts = np.bincount(V[:, i], minlength=P.shape[1])
        agree[i] = counts[winner[i]] / k
        rest = np.delete(counts, winner[i])
        margin[i] = (counts[winner[i]] - (rest.max() if rest.size else 0)) / k
    return agree, margin


def b3_floor_quantile(tr, te, default=0.0184):
    """
    Where B3's strong-match constant sits in its OWN similarity distribution.

    B3 ships 0.50, set by inspection on the hybrid semantic+lexical scale. Arm
    A's archive is TF-IDF cosine, whose similarities live on a different scale
    entirely -- B3's median top-1 is 0.72 against Arm A's, which is far lower --
    so copying 0.50 across would not mean the same thing, and a first attempt
    to derive Arm A's floor independently (the point where transfer crosses
    50%) fell off the bottom of the scale and emptied the escalate tier. That
    is the exact collapse run.py's docstring warns about.

    What transfers between the scales is the POSITION: 0.50 excludes the
    least-supported 1.8% of tickets Arm B sees, and the same position in Arm
    A's distribution excludes the tickets Arm A has least to go on. Returned as
    a quantile so the caller can apply it to its own calibration data.

    Computed rather than written down, so it follows B3 if B3 is retuned.
    Falls back to the measured value if the bundle or artifact is absent,
    because this is a reporting detail and should not stop the run.
    """
    try:
        import joblib
        from shared.artifacts import load_artifact
        from shared.encoders import build_embeddings
        from .pipeline import retrieval_scores, rows_for
        b3 = joblib.load(os.path.join(os.path.dirname(__file__), "..", "..",
                                      "results", "deploy", "recommendation.joblib"))
        up, _ = load_artifact("classification")
        classes = np.array([str(c) for c in up["classes"]], dtype=object)
        pred = classes[up["test_proba"].astype(float).argmax(1)]
        E_tr, E_te, *_ = build_embeddings(tr, te)
        _, S_te, corpus, _ = retrieval_scores(tr, te, E_tr, E_te)
        R = rows_for(S_te, pred, corpus)
        sim = np.array([r[0]["sim"] if r else 0.0 for r in R])
        return float((sim < float(b3["strong_match"])).mean())
    except Exception as e:
        print(f"    (could not locate B3's floor -- using {default}: {e})")
        return default


def retrieval(tr, te):
    """
    Arm A's archive, exactly as Table 4.5 measures it.

    Plain TF-IDF cosine over resolved training tickets, with the vectoriser
    fitted on the corpus rather than on the whole training split -- which is
    what run_recommendation() does, and the difference is not cosmetic: a
    vocabulary fitted on unresolved tickets too would weight terms differently.

    No category filter. Arm B filters retrieval by B1's predicted category and
    its Table 4.6 number includes that advantage; Arm A's does not, and giving
    it one here would be scoring a model the thesis never reported. The arms
    are compared as they are.

    Returns (S_tr, S_te, corpus) with corpus shaped for pipeline.rows_for().
    """
    corpus = tr[tr["res_clean"].str.strip() != ""].copy().reset_index(drop=True)
    vec = make_vectorizer()
    C = vec.fit_transform(corpus["text"])
    S_tr = cosine_similarity(vec.transform(tr["text"]), C)
    S_te = cosine_similarity(vec.transform(te["text"]), C)
    meta = {
        "pid": corpus["latent_problem_id"].values,
        "category": corpus["Category"].values.astype(object),
        "team": corpus["Assigned Team"].values.astype(object),
        "resolution": list(corpus["res_clean"].values),
        "ticket_id": np.array([str(t) for t in corpus["Ticket ID"].values],
                              dtype=object),
    }
    return S_tr, S_te, meta
