"""
Does the evaluation survive the split protocol the proposal actually promised?

Slide 18 of the approved proposal commits to a "chronological 80/20 split", and
states the reason plainly: "results will reflect performance on future tickets".
The implemented pipeline uses a stratified RANDOM split (analysis/preprocess.py).
The two are not interchangeable. A random split lets a model train on tickets
from the same weeks as the tickets it is tested on; a chronological split does
not, and is the only one of the two that answers the question the proposal asked.

This script runs the Arm B chain -- head selection, context-block ablation, B1,
B2 and B3 -- twice, under both protocols, through the SAME code. Anything that
differs between the two columns is therefore attributable to the split and not
to a reimplementation.

Three things it deliberately does not do:

  * It does not touch any table in Chapter Four. It writes new tables only.
  * It does not reuse shared.encoders.build_embeddings, whose cache key is the
    encoder preference and NOT the split -- calling it with a chronological
    split silently returns the vectors belonging to the stratified one. The
    whole corpus is encoded once here and sliced per split, which is both
    correct and faster, and guarantees the two protocols see identical vectors
    for the same ticket.
  * It does not call shared.heads.select_head, whose cache key is the task name
    and NOT the split, and which would therefore hand the chronological run a
    head chosen by cross-validation on the stratified training set. The head is
    instead held fixed at the selection the thesis published for each task.
    Holding it constant is also the better comparison: with the head fixed, the
    split protocol is the only thing that varies between the two columns.
    Context-block selection and the retrieval blend weight ARE re-chosen per
    split, because both are fitted on training data alone and a protocol that
    changes the training data should be allowed to change them.

Run:  .venv/bin/python -m analysis.split_protocol
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.metrics.pairwise import cosine_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from shared.paths import SEED, CV                       # noqa: E402
from shared.data import raw_text                         # noqa: E402
from shared.context import build_blocks, assemble        # noqa: E402
from shared.heads import get_head, ablate               # noqa: E402
from shared.metrics import save_table, clf_metrics, rank_metrics   # noqa: E402
from shared.encoders import tfidf_vectorizer           # noqa: E402

PROC = os.path.join(ROOT, "data", "processed")
CACHE = os.path.join(ROOT, "results", "cache")
TEST_SIZE = 0.20

# Mirrors models/classification/run.py and models/routing/run.py so that the
# selection this script performs is the selection the pipeline performs.
B1_SPEC = [("text only", ["text"]),
           ("+ department context", ["text", "dept"]),
           ("+ time context", ["text", "dept", "time"]),
           ("+ text-shape context", ["text", "dept", "time", "shape"])]
B2_SPEC = B1_SPEC + [("+ predicted-category context",
                      ["text", "dept", "time", "shape", "cat"])]
BLEND_GRID = [0.0, 0.25, 0.5, 0.6, 0.75, 0.9, 1.0]

# The heads the thesis selected and deployed (Table 4.7). Held fixed across
# both protocols: see the module docstring.
B1_HEAD = "k-NN (cosine)"
B2_HEAD = "Linear SVM"


# ==========================================================================
# Encoding the corpus once
# ==========================================================================
def encode_corpus(d):
    """
    Encode every ticket once, under a cache key of this script's own.

    Deliberately not build_embeddings(): see the module docstring. The key
    records the row count so a re-screened corpus cannot silently reuse stale
    vectors.
    """
    os.makedirs(CACHE, exist_ok=True)
    key = os.path.join(CACHE, f"emb_corpus_{len(d)}.npz")
    if os.path.exists(key):
        z = np.load(key, allow_pickle=True)
        meta = json.loads(str(z["meta"]))
        print(f"  [cache] corpus embeddings reloaded -- {meta['encoder']} "
              f"({meta['dim']}d, {len(d)} rows)")
        return z["E"], meta["encoder"], meta["dim"]

    from shared.encoders import encode_sbert, encode_lsa
    texts = list(raw_text(d))
    t0 = time.time()
    try:
        # encode_sbert takes two sequences; the corpus goes in the first and a
        # single throwaway row in the second, so one model load serves both.
        E, _, name, dim = encode_sbert(texts, texts[:1])
    except Exception as e:
        print(f"  [encoder] falling back to LSA as allowed by Sec. 3.11 ({e})")
        E, _, name, dim = encode_lsa(texts, texts[:1])
    secs = round(time.time() - t0, 1)
    np.savez_compressed(key, E=E, meta=json.dumps(
        {"encoder": name, "dim": int(dim), "encode_seconds": secs,
         "rows": int(len(d))}))
    print(f"  encoder: {name}  dim={dim}  encode={secs}s  rows={len(d)}")
    return E, name, int(dim)


# ==========================================================================
# The two split protocols
# ==========================================================================
def make_split(d, kind):
    """
    Row positions for (train, test) under one protocol.

    'stratified' reproduces analysis/preprocess.py exactly -- same seed, same
    test size, same stratification column -- so that its column of results can
    be checked against the published tables before the other column is trusted.

    'chronological' is slide 18's protocol: order by creation time and cut, so
    every test ticket arrives after every training ticket.
    """
    pos = np.arange(len(d))
    if kind == "stratified":
        tr, te = train_test_split(pos, test_size=TEST_SIZE, random_state=SEED,
                                  stratify=d["Category"].values)
        return np.sort(tr), np.sort(te)
    if kind == "chronological":
        order = np.argsort(pd.to_datetime(d["Created"]).values, kind="stable")
        cut = int(round(len(d) * (1 - TEST_SIZE)))
        return np.sort(order[:cut]), np.sort(order[cut:])
    raise ValueError(kind)


def overlap_diagnostics(d, i_tr, i_te):
    """
    How much precedent the test tickets actually have.

    This is what decides whether the two protocols can differ at all. If the
    corpus spreads every underlying problem evenly across the whole period,
    cutting by date is close to cutting at random and the columns will agree --
    which is a fact about the corpus, not evidence that the protocol is
    immaterial. Reported either way so the comparison can be read honestly.
    """
    pid = d["latent_problem_id"].values
    ptr, pte = set(pid[i_tr]), set(pid[i_te])
    seen = np.isin(pid[i_te], list(ptr))
    cat_tr, cat_te = set(d["Category"].values[i_tr]), set(d["Category"].values[i_te])
    team_tr = set(d["Assigned Team"].values[i_tr])
    team_te = set(d["Assigned Team"].values[i_te])
    return {
        "Problems in train": len(ptr),
        "Problems in test": len(pte),
        "Test problems unseen in train": len(pte - ptr),
        "Test tickets with a known problem %": round(100 * float(seen.mean()), 1),
        "Categories missing from train": len(cat_te - cat_tr),
        "Teams missing from train": len(team_te - team_tr),
    }


# ==========================================================================
# One protocol, end to end
# ==========================================================================
def run_protocol(d, E, kind, enc_name, dim):
    print(f"\n{'='*72}\n  {kind.upper()} SPLIT\n{'='*72}")
    i_tr, i_te = make_split(d, kind)
    tr, te = d.iloc[i_tr].reset_index(drop=True), d.iloc[i_te].reset_index(drop=True)
    E_tr, E_te = E[i_tr], E[i_te]
    print(f"  {len(tr):,} train / {len(te):,} test")

    diag = overlap_diagnostics(d, i_tr, i_te)
    for k, v in diag.items():
        print(f"    {k:42s} {v}")

    blocks, fitter = build_blocks(tr, te, E_tr, E_te)
    out = {"Split protocol": kind, "Train": len(tr), "Test": len(te), **diag}

    # ---- B1: category ----------------------------------------------------
    print("\n  B1  ticket classification")
    y_tr, y_te = tr["Category"].values, te["Category"].values
    classes = sorted(pd.unique(np.concatenate([y_tr, y_te])))
    head1 = B1_HEAD
    keys1, label1, a1 = ablate("Ticket classification", blocks, y_tr, head1,
                               len(classes), [], B1_SPEC)
    X1_tr, X1_te = assemble(blocks, keys1, a1)
    _, est1, _ = get_head(head1, len(classes))
    m1 = est1.__class__(**est1.get_params()).fit(X1_tr, y_tr)
    pred1 = m1.predict(X1_te)
    r1 = clf_metrics(y_te, pred1, "Ticket classification", f"B: {head1} + context")
    print(f"    head {head1}  features {label1}  alpha {a1}  "
          f"macro F1 {r1['F1 (macro)']:.4f}  accuracy {r1['Accuracy']:.4f}")
    out.update({"B1 head": head1, "B1 features": label1,
                "B1 accuracy": r1["Accuracy"], "B1 macro F1": r1["F1 (macro)"]})

    # out-of-fold category distribution, which is what B2 is entitled to see
    n_jobs = 1 if head1 == "XGBoost" else -1
    P_oof = cross_val_predict(est1.__class__(**est1.get_params()), X1_tr, y_tr,
                              cv=CV, method="predict_proba", n_jobs=n_jobs)
    oof_cols = list(est1.__class__(**est1.get_params()).fit(X1_tr, y_tr).classes_)
    P_te = m1.predict_proba(X1_te)
    # widen both to the full class list, in a fixed order
    def widen(P, src):
        W = np.zeros((P.shape[0], len(classes)))
        for j, c in enumerate(src):
            W[:, classes.index(c)] = P[:, j]
        return W
    P_oof, P_te = widen(P_oof, oof_cols), widen(P_te, list(m1.classes_))
    agree = float((np.array(classes)[P_oof.argmax(1)] == y_tr).mean())
    print(f"    out-of-fold category agreement {agree:.4f}  "
          f"(this is the error B2 inherits)")
    out["B1 out-of-fold agreement"] = round(agree, 4)

    # ---- B2: routing -----------------------------------------------------
    print("\n  B2  resolver routing")
    blocks["cat"] = (fitter.fit_extra("cat", P_oof.astype(float)),
                     fitter.apply_extra("cat", P_te.astype(float)))
    t_tr, t_te = tr["Assigned Team"].values, te["Assigned Team"].values
    teams = sorted(pd.unique(np.concatenate([t_tr, t_te])))
    head2 = B2_HEAD
    keys2, label2, a2 = ablate("Resolver routing", blocks, t_tr, head2,
                               len(teams), [], B2_SPEC)
    X2_tr, X2_te = assemble(blocks, keys2, a2)
    _, est2, _ = get_head(head2, len(teams))
    m2 = est2.__class__(**est2.get_params()).fit(X2_tr, t_tr)
    r2 = clf_metrics(t_te, m2.predict(X2_te), "Resolver routing",
                     f"B: {head2} + context")
    print(f"    head {head2}  features {label2}  alpha {a2}  "
          f"macro F1 {r2['F1 (macro)']:.4f}  accuracy {r2['Accuracy']:.4f}")
    out.update({"B2 head": head2, "B2 features": label2,
                "B2 accuracy": r2["Accuracy"], "B2 macro F1": r2["F1 (macro)"]})

    # ---- B3: retrieval ---------------------------------------------------
    print("\n  B3  resolution recommendation")
    has = tr["Resolution Notes"].fillna("").str.strip() != ""
    corpus = tr[has].reset_index(drop=True)
    Ec = E_tr[has.values]
    cpid = corpus["latent_problem_id"].values
    ccat = corpus["Category"].values
    qpid = te["latent_problem_id"].values

    vec = tfidf_vectorizer()
    C_lex = vec.fit_transform(raw_text(corpus))
    Q_lex = vec.transform(raw_text(te))

    # blend weight by leave-one-out retrieval on the corpus; queries never seen
    S_lo_sem = Ec @ Ec.T
    S_lo_lex = cosine_similarity(C_lex, C_lex)
    best_w, best_s = 1.0, -1.0
    for w in BLEND_GRID:
        B = w * S_lo_sem + (1 - w) * S_lo_lex
        np.fill_diagonal(B, -np.inf)
        hit = float((cpid[B.argmax(1)] == cpid).mean())
        if hit > best_s:
            best_w, best_s = w, hit
    print(f"    blend weight selected on train: w_semantic={best_w} "
          f"(leave-one-out Top-1 {best_s:.4f})")

    S = best_w * (E_te @ Ec.T) + (1 - best_w) * cosine_similarity(Q_lex, C_lex)
    # category-filtered, using B1's PREDICTION -- never the true category
    ranked = []
    for i in range(S.shape[0]):
        s = S[i]
        mask = ccat == pred1[i]
        if mask.sum() >= 10:
            s = np.where(mask, s, -np.inf)
        ranked.append([cpid[j] for j in np.argsort(-s)[:10]])
    r3 = rank_metrics(ranked, qpid)
    print(f"    Top-1 {r3['Top-1']:.4f}  Top-5 {r3['Top-5']:.4f}  "
          f"MRR {r3['MRR']:.4f}  (corpus {len(corpus):,} tickets)")
    out.update({"B3 blend w_semantic": best_w, "B3 archive": len(corpus),
                "B3 Top-1": r3["Top-1"], "B3 Top-5": r3["Top-5"],
                "B3 MRR": r3["MRR"]})
    return out


# ==========================================================================
def main():
    t0 = time.time()
    d = pd.read_csv(os.path.join(PROC, "clean.csv"), dtype=str).fillna("")
    print(f"corpus {len(d):,} screened tickets, "
          f"{pd.to_datetime(d['Created']).min():%Y-%m-%d} to "
          f"{pd.to_datetime(d['Created']).max():%Y-%m-%d}")
    E, enc_name, dim = encode_corpus(d)

    rows = [run_protocol(d, E, k, enc_name, dim)
            for k in ("stratified", "chronological")]
    df = pd.DataFrame(rows)

    # ---- is the reproduction faithful? -----------------------------------
    # The stratified column must land on the published figures, or the
    # chronological column means nothing. Checked, not assumed.
    print(f"\n{'='*72}\n  REPRODUCTION CHECK\n{'='*72}")
    published = {"B1 macro F1": 0.8793, "B2 macro F1": 0.6888, "B3 Top-1": 0.9102}
    s = df[df["Split protocol"] == "stratified"].iloc[0]
    worst = 0.0
    for k, want in published.items():
        got = float(s[k])
        worst = max(worst, abs(got - want))
        flag = "ok" if abs(got - want) <= 0.02 else "DIVERGENT"
        print(f"    {k:16s} reproduced {got:.4f}  published {want:.4f}  "
              f"delta {got - want:+.4f}  {flag}")
    if worst > 0.02:
        print("\n  [WARN] the stratified column does not reproduce the published\n"
              "  tables within 0.02. Treat the chronological column as not yet\n"
              "  comparable and find the divergence before citing either.")
    else:
        print("\n  reproduction is faithful; the chronological column is comparable")

    # ---- what the protocol costs ------------------------------------------
    c = df[df["Split protocol"] == "chronological"].iloc[0]
    print(f"\n{'='*72}\n  WHAT THE PROMISED PROTOCOL COSTS\n{'='*72}")
    for k in ("B1 macro F1", "B2 macro F1", "B3 Top-1", "B3 MRR"):
        print(f"    {k:16s} stratified {float(s[k]):.4f}  ->  "
              f"chronological {float(c[k]):.4f}   "
              f"{float(c[k]) - float(s[k]):+.4f}")
    print(f"\n    test tickets whose problem the archive has seen: "
          f"{s['Test tickets with a known problem %']}% stratified, "
          f"{c['Test tickets with a known problem %']}% chronological")
    print(f"    problems absent from training: "
          f"{s['Test problems unseen in train']} stratified, "
          f"{c['Test problems unseen in train']} chronological")

    cols = ["Split protocol", "Train", "Test",
            "B1 head", "B1 features", "B1 accuracy", "B1 macro F1",
            "B1 out-of-fold agreement",
            "B2 head", "B2 features", "B2 accuracy", "B2 macro F1",
            "B3 archive", "B3 blend w_semantic", "B3 Top-1", "B3 Top-5", "B3 MRR",
            "Problems in train", "Problems in test",
            "Test problems unseen in train",
            "Test tickets with a known problem %",
            "Categories missing from train", "Teams missing from train"]
    save_table(df[[c for c in cols if c in df]], "t431_split_protocol.csv",
               "Table 4.31 -- the Arm B chain evaluated under both split "
               "protocols. Slide 18 of the approved proposal specifies a "
               "chronological 80/20 split; the pipeline implemented a "
               "stratified random one. Both columns are produced by the same "
               "code, so the difference is the protocol")
    print(f"\n  total runtime: {time.time() - t0:.1f}s")
    return df


if __name__ == "__main__":
    main()
