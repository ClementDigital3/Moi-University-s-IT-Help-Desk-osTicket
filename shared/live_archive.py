"""
The resolutions this help desk has actually applied, added to what it searches.

The problem
-----------
B3 searches an archive built at `make export` time from the training split:
3345 resolved tickets, frozen. A ticket the desk resolves tomorrow is written
to results/helpdesk.db and never seen again by the models. So the archive that
decides what can be answered automatically is the one shipped with the code,
not the one the institution is accumulating -- which is the opposite of
Section 1.1's premise that the help desk record "accumulates".

This module closes that. Resolved tickets from the live database are encoded
with the SAME encoder and the SAME lexical vocabulary the deployed bundle
carries, appended to its matrices, and searched alongside the training
archive. A new ticket can then match a fix a colleague wrote last week.

What is allowed in, and why the rules are strict
------------------------------------------------
Three filters, each closing a way the archive could poison itself. They are
the same concern shared/feedback.py raises about labels, applied to
resolutions, where it bites harder: a wrong label misroutes a ticket, a wrong
archived resolution gets TOLD TO SOMEONE as the answer.

  auto-resolved tickets are excluded.
      A ticket the gate closed by copying an archived fix is not evidence that
      the fix was right -- it is a copy of the archive talking to itself. Let
      those back in and every auto-resolution raises the apparent support for
      the answer that produced it, so confidence grows with repetition rather
      than with evidence. That is the feedback loop Section 5.4.2 warns about,
      running unsupervised.

  reopened tickets are excluded, permanently.
      A reopen is the one hard signal that an answer did not work. A ticket
      that was reopened and later resolved again is kept out even though it
      now has a good resolution, because the simplest reading -- that the
      second answer is sound -- is not safe enough to act on unattended.

  trivial resolutions are excluded.
      "Fixed", "done", "sorted". A resolution has to be long enough to tell
      the next person what was done; below MIN_RESOLUTION characters it cannot.

What this does NOT do
---------------------
It does not retrain anything and it does not touch the gate's calibration.
That matters, because the gate's risk bound -- at most alpha wrong among the
tickets it closes alone, at 90% confidence -- was established on the training
archive by models/autoresolve/run.py. Tickets retrieved from the desk are
outside that calibration: nothing has measured how often a desk-written
resolution transfers. So by default they can be SUGGESTED but never
auto-applied; see DESK_CAN_AUTO in models/autoresolve/predict.py. The archive
grows immediately, the guarantee does not get quietly extended to cover
evidence it was never computed over.
"""
import os
import threading

import numpy as np

from .paths import ROOT

# A resolution shorter than this is a sign-off, not an answer.
MIN_RESOLUTION = 40

# Where a retrieved match came from. Carried through B3's output so the gate,
# the interface and the thesis can all tell the two apart.
TRAINING, DESK = "archive", "desk"

_LOCK = threading.Lock()
_CACHE = {"key": None, "value": None}


def _db_path():
    from . import db
    return getattr(db, "DB", os.path.join(ROOT, "results", "helpdesk.db"))


def rows():
    """
    Resolved tickets the desk has produced that are safe to search.

    One query, with the exclusions expressed as NOT EXISTS against the event
    log rather than as flags on the ticket -- the events are the record of what
    happened, and a flag could be written without one.
    """
    from . import db
    if not os.path.exists(_db_path()):
        return []
    con = db.connect()
    try:
        cur = con.execute(
            """
            SELECT t.id, t.ref, t.subject, t.description, t.category,
                   t.team, t.resolution, t.closed_at
              FROM tickets t
             WHERE t.status = 'resolved'
               AND t.resolution IS NOT NULL
               AND LENGTH(TRIM(t.resolution)) >= ?
               AND t.duplicate_of IS NULL
               AND NOT EXISTS (SELECT 1 FROM events e
                                WHERE e.ticket_id = t.id
                                  AND e.kind = 'auto_resolved')
               AND NOT EXISTS (SELECT 1 FROM events e
                                WHERE e.ticket_id = t.id
                                  AND e.kind = 'reopened')
             ORDER BY t.id
            """, (MIN_RESOLUTION,))
        return [dict(r) for r in cur.fetchall()]
    except Exception:
        # A missing or half-built database must not take the search down. The
        # training archive alone is the pre-existing behaviour, so falling back
        # to it is the safe direction.
        return []
    finally:
        con.close()


def _signature(rs):
    """Cheap identity for the set, so encoding happens only when it changes."""
    return (len(rs), rs[-1]["id"] if rs else 0,
            rs[-1]["closed_at"] if rs else "")


def extend(bundle):
    """
    `bundle` with the desk's resolutions appended to every parallel array.

    Returns the bundle unchanged when there is nothing to add, so the common
    case costs one small query and no copying. The appended rows are encoded
    with bundle["encoder"] and bundle["lex_vectorizer"] -- not with a fresh
    one -- because a second vocabulary would put the live tickets in a
    different space from the archive and every similarity between them would
    be meaningless.
    """
    rs = rows()
    if not rs:
        return bundle
    key = _signature(rs)
    with _LOCK:
        if _CACHE["key"] == key and _CACHE["value"] is not None:
            return _CACHE["value"]

        from .serving import encode
        from scipy.sparse import vstack

        texts = [f"{(r['subject'] or '').strip()}. "
                 f"{(r['description'] or '').strip()}".strip() for r in rs]
        try:
            emb = encode(bundle["encoder"], texts)
            lex = bundle["lex_vectorizer"].transform(texts)
        except Exception:
            return bundle

        records = [{"Ticket ID": r["ref"], "Subject": r["subject"],
                    "Category": r["category"], "Assigned Team": r["team"],
                    "Resolution Notes": r["resolution"],
                    "__source__": DESK} for r in rs]

        out = dict(bundle)
        out["embeddings"] = np.vstack([bundle["embeddings"], emb])
        out["lex_matrix"] = vstack([bundle["lex_matrix"], lex]).tocsr()
        out["records"] = list(bundle["records"]) + records
        out["categories"] = list(bundle["categories"]) + [r["category"] for r in rs]
        out["__desk_from__"] = len(bundle["records"])   # index of the first live row
        _CACHE.update({"key": key, "value": out})
        return out


def extend_lexical(retrieval):
    """
    The same addition for a purely lexical archive -- Arm A's.

    Arm A has no encoder: it searches one TF-IDF matrix built from its own
    vocabulary. So the live tickets are transformed with THAT vectoriser and
    stacked onto THAT matrix. Separate from extend() rather than generalised
    with it, because the two arms keep deliberately different representations
    and a shared helper would invite someone to give them the same one.
    """
    rs = rows()
    if not rs:
        return retrieval
    key = ("lex",) + _signature(rs)
    with _LOCK:
        if _CACHE.get("lex_key") == key and _CACHE.get("lex_value") is not None:
            return _CACHE["lex_value"]
        from scipy.sparse import vstack
        texts = [f"{(r['subject'] or '').strip()}. "
                 f"{(r['description'] or '').strip()}".strip() for r in rs]
        try:
            extra = retrieval["vectorizer"].transform(texts)
        except Exception:
            return retrieval
        out = dict(retrieval)
        out["matrix"] = vstack([retrieval["matrix"], extra]).tocsr()
        out["records"] = list(retrieval["records"]) + [
            {"Ticket ID": r["ref"], "Subject": r["subject"],
             "Category": r["category"], "Assigned Team": r["team"],
             "Resolution Notes": r["resolution"], "__source__": DESK}
            for r in rs]
        _CACHE.update({"lex_key": key, "lex_value": out})
        return out


def summary():
    """What is in the live half of the archive, for the interface to report."""
    rs = rows()
    return {"tickets": len(rs),
            "teams": sorted({r["team"] for r in rs if r["team"]}),
            "newest": rs[-1]["closed_at"] if rs else None,
            "min_resolution_chars": MIN_RESOLUTION}
