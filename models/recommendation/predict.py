"""
Inference for Arm B model B3 — rank resolved tickets by similarity.

`category` narrows the candidates to what B1 predicted, which is the
context-aware variant the evaluation selected. Pass None to retrieve over the
whole archive.
"""
import os
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity

from shared import gate, live_archive
from shared.serving import ticket_frame, encode
from .export import BUNDLE

_B = {}

# Two resolutions describing the same fix often differ only in their closing
# line -- "Ticket closed", "User confirmed the issue was resolved". Grouping on
# exact text leaves the resolver reading one fix three times, which is the
# problem collapsing was meant to solve.
#
# The rule itself now lives in shared/gate.py, because B4 reasons about this
# same list and the two have to collapse it identically. If they did not, the
# gate's "three distinct answers" would describe a different screen than the
# resolver is looking at, and its features would be about a ticket nobody sees.
# Calibrated on the held-out set: at this similarity every flagged pair shared
# the same underlying problem (47 of 924 queries). A duplicate is not a separate
# capability -- it is this model's own similarity scale at its top end, which is
# why it needs no new objective to justify it.
DUPLICATE_ABOVE = 0.85

# How often the retrieved resolution actually transfers -- that is, shares the
# query's underlying problem, so the same fix applies. Measured on the held-out
# set, by similarity band:
#
#     >= 0.80   0.988      0.60-0.70   0.865
#     0.70-0.80 0.960      0.50-0.60   0.641
#
# The bands below name those rates rather than inventing labels. A resolver
# deciding whether to apply someone else's fix needs the rate, not a colour.
APPLICABILITY = [
    (0.80, "very likely to apply", 0.988),
    (0.70, "likely to apply", 0.960),
    (0.60, "may apply", 0.865),
    (0.50, "uncertain", 0.641),
    (0.00, "unlikely to apply", 0.000),
]
# At or above this the interface offers to resolve the ticket with the
# suggestion outright, rather than merely showing it for reference.
RESOLVE_ABOVE = 0.70

# Retrieve more tickets than are shown, so that distinct resolutions can be
# ranked by how much evidence stands behind each. Table 4.19: collapsing the
# top 15 and ordering by summed similarity across the tickets backing a fix
# lifts the chance the first option applies from 0.897 to 0.920, at no cost but
# a wider retrieval. Four distinct options is what that leaves on screen.
GROUP_FROM = 15
SHOW_RESOLUTIONS = 4


def _applicability(sim):
    for floor, label, rate in APPLICABILITY:
        if sim >= floor:
            return {"band": label, "observed_transfer_rate": rate, "floor": floor}
    return {"band": "unlikely to apply", "observed_transfer_rate": 0.0, "floor": 0.0}


def load(path=BUNDLE):
    if path not in _B:
        if not os.path.exists(path):
            raise SystemExit(f"no bundle at {path}\nrun:  make m3-export")
        _B[path] = joblib.load(path)
    return _B[path]


def predict(subject="", description="", category=None, top_k=GROUP_FROM,
            frame=None, bundle=None):
    # The shipped archive, plus whatever this help desk has resolved since --
    # same encoder, same vocabulary, one search. See shared/live_archive.py for
    # what is allowed in and why auto-resolved and reopened tickets are not.
    b = live_archive.extend(bundle or load())
    f = frame if frame is not None else ticket_frame(subject, description)
    raw = f"{f['Subject'].iloc[0]}. {f['Description'].iloc[0]}".strip()

    q_sem = encode(b["encoder"], [raw])
    s_sem = (q_sem @ b["embeddings"].T)[0]
    s_lex = cosine_similarity(b["lex_vectorizer"].transform(f["text"]),
                              b["lex_matrix"])[0]
    w = b["blend_w"]
    sim = w * s_sem + (1 - w) * s_lex

    scoped = sim
    filtered = False
    if category:
        mask = np.array(b["categories"]) == category
        if mask.sum() >= top_k:
            scoped = np.where(mask, sim, -np.inf)
            filtered = True

    top = np.argsort(-scoped)[:top_k]
    top = [int(i) for i in top if np.isfinite(scoped[i])]
    recs = b["records"]
    thresh = b["strong_match"]
    out = [{
        "ticket_id": recs[i]["Ticket ID"], "subject": recs[i]["Subject"],
        "category": recs[i]["Category"], "team": recs[i]["Assigned Team"],
        "resolution": recs[i]["Resolution Notes"],
        "similarity": round(float(sim[i]), 4),
        "weak": bool(sim[i] < thresh),
        "source": recs[i].get("__source__", live_archive.TRAINING),
    } for i in top]

    dup = out[0] if out and out[0]["similarity"] >= DUPLICATE_ABOVE else None
    # Collapse to DISTINCT resolutions. Of five retrieved tickets only about two
    # carry different answers, and for roughly a quarter of queries all five are
    # the same fix repeated. A resolver wants a short list of options, not one
    # option listed five times; the count of tickets behind each is itself
    # evidence, so it is kept rather than discarded.
    ids = gate.fix_ids([m["resolution"] for m in out])
    byid = {}
    for m, gid in zip(out, ids):
        m["fix"] = gid
        hit = byid.get(gid)
        if hit:
            hit["seen_in"] += 1
            hit["tickets"].append(m["ticket_id"])
            hit["evidence"] += m["similarity"]
        else:
            byid[gid] = {
                "resolution": (m["resolution"] or "").strip(),
                "seen_in": 1, "tickets": [m["ticket_id"]],
                "ticket_id": m["ticket_id"], "subject": m["subject"],
                "category": m["category"], "team": m["team"],
                "similarity": m["similarity"], "weak": m["weak"],
                "source": m["source"],
                "evidence": m["similarity"],
                "applicability": _applicability(m["similarity"]),
                "can_resolve": bool(m["similarity"] >= RESOLVE_ABOVE),
            }
    grouped = list(byid.values())
    # ordered by the evidence standing behind each fix, not by the single
    # closest ticket that happens to mention it
    grouped.sort(key=lambda g: g["evidence"], reverse=True)
    for g in grouped:
        g["evidence"] = round(g["evidence"], 4)
    grouped = grouped[:SHOW_RESOLUTIONS]

    return {
        "matches": out[:5],
        # The full ranked list, in the shape shared/gate.py expects. B4 reasons
        # over all of it -- how many distinct answers the archive holds, how
        # much of it stands behind the leading one -- which the top five cannot
        # show. Published here rather than retrieved a second time by the gate,
        # so both are looking at one ranking.
        "ranked": [{"sim": m["similarity"], "category": m["category"],
                    "team": m["team"], "fix": m["fix"],
                    "ticket_id": m["ticket_id"], "resolution": m["resolution"]}
                   for m in out],
        "resolutions": grouped,
        "resolve_above": RESOLVE_ABOVE,
        "duplicate_of": dup,
        "duplicate_above": DUPLICATE_ABOVE,
        "strong_match": bool(out and out[0]["similarity"] >= thresh),
        "threshold": thresh,
        "top_similarity": out[0]["similarity"] if out else 0.0,
        "category_filtered": filtered,
        "variant": b["best_variant"],
    }


def card():
    b = load()
    return {
        "name": "Historical-resolution recommendation",
        "thesis": "B3",
        "objective": "Objective 4 / RQ4",
        "head": b["best_variant"],
        "features": f"semantic + lexical blend (w={b['blend_w']}), category-filtered",
        "encoder": b["encoder"],
        "classes": len(b["records"]),
        "metrics": [
            {"label": "Top-1", "value": b.get("top1")},
            {"label": "MRR", "value": b.get("mrr")},
        ],
        "note": ("Retrieval, not classification — it ranks rather than committing, "
                 "which is why it is the most forgiving of the three decisions. "
                 "The one decision where Arm B beats Arm A outright."),
    }
