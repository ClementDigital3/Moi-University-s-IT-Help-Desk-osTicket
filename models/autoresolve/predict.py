"""
Inference for Arm B model B4 — should this ticket be resolved without a person?

Takes what B1, B2 and B3 already returned and answers with an action rather
than a label:

    auto      close it now, applying the archive's leading resolution
    suggest   put that resolution on screen, but a person confirms it
    escalate  hand it to a person with no answer pre-filled

The threshold separating the first from the rest was not chosen here. It comes
from the bundle, where the export put the value that a risk-control procedure
selected on a calibration split -- so "auto" means "inside the tolerance the
institution set", not "scored highly".

Every withheld ticket is returned with reasons. That is the point of the whole
component: a resolver should receive the tickets the system could not make
sense of, and should be told what about them it could not make sense of.
"""
import os
import numpy as np
import joblib

from shared import gate, live_archive
from .export import BUNDLE

_B = {}

ACTIONS = ("auto", "suggest", "escalate")


# May a resolution written by this help desk close a ticket with no person?
# False until a calibration run measures how often desk-written answers
# transfer, the way models/autoresolve/run.py measured it for the training
# archive. Flipping this without that run would void the risk guarantee.
DESK_CAN_AUTO = False


def load(path=BUNDLE):
    if path not in _B:
        if not os.path.exists(path):
            raise SystemExit(f"no bundle at {path}\nrun:  make m4-export")
        b = joblib.load(path)
        if list(b.get("features", [])) != list(gate.FEATURES):
            # A bundle whose columns mean something different from what
            # gate.build() now produces would still predict, silently, from
            # misaligned features. Refuse instead.
            raise SystemExit(
                f"the gate bundle at {path} was built with a different feature "
                f"set\n  bundle: {b.get('features')}\n  code:   "
                f"{list(gate.FEATURES)}\nrun:  make m4 && make m4-export")
        _B[path] = b
    return _B[path]


def _team_vector(b2, classes):
    """B2's scores in the bundle's class order, from what its predictor returned."""
    got = {d["label"]: float(d["score"]) for d in b2.get("ranked", [])}
    return np.array([got.get(c, 0.0) for c in classes], dtype=float)


def predict(b1, b2, b3, n_tokens=None, subject="", description="", bundle=None):
    """
    b1, b2, b3 : the dicts the three predictors returned for THIS ticket.
    n_tokens   : length of the ticket; counted from the text if not given.

    Returns the action, the calibrated probability behind it, the resolution it
    would apply, and -- when it declines -- why.
    """
    b = bundle or load()
    if n_tokens is None:
        n_tokens = len(f"{subject} {description}".split())

    # The team the ticket will ACTUALLY go to. When B2 abstains the destination
    # is first line, not the specialist team it declined to commit to, and the
    # gate has to be told about the real destination -- otherwise its agreement
    # features describe a routing that will not happen.
    team_label = b2.get("first_line") if b2.get("abstain") else b2.get("label")
    f = gate.build(
        np.asarray(b1["proba_vector"], dtype=float).reshape(-1),
        b1["label"],
        _team_vector(b2, b["team_classes"]),
        team_label,
        b3.get("ranked", []),
        n_tokens,
    )
    p = float(b["model"].predict_proba(gate.matrix([f]))[0, 1])

    lead = (b3.get("resolutions") or [None])[0]
    sim = float(f["sim_top"])
    if p >= b["threshold"]:
        action = "auto"
    elif sim >= b["strong_match"]:
        action = "suggest"
    else:
        action = "escalate"

    # The guarantee covers the archive it was computed on. A resolution the
    # desk wrote after export is searched (shared/live_archive.py) and can be
    # offered, but closing a ticket on one alone would be claiming a bound
    # nobody has measured: run.py established "at most alpha wrong, at 90%
    # confidence" over the training archive, and no equivalent number exists
    # for desk-written answers. So the action is stepped down one level and
    # says so. Set DESK_CAN_AUTO once a calibration run covers them.
    from_desk = (lead or {}).get("source") == live_archive.DESK
    if from_desk and action == "auto" and not DESK_CAN_AUTO:
        action = "suggest"
        downgraded = True
    else:
        downgraded = False

    why = gate.reasons(f, b["reference"]) if action != "auto" else []
    return {
        "action": action,
        "confidence": round(p, 4),
        "threshold": round(float(b["threshold"]), 4),
        "alpha": b["alpha"],
        "delta": b["delta"],
        "strong_match": b["strong_match"],
        # What it would apply, and what the archive bases that on.
        "resolution": (lead or {}).get("resolution"),
        "from_ticket": (lead or {}).get("ticket_id"),
        "backed_by": int(f["backing"]),
        "distinct_answers": int(f["n_fixes"]),
        "team": team_label,
        "category": b1["label"],
        "why": why,
        "source": (lead or {}).get("source", live_archive.TRAINING),
        "held_for_calibration": downgraded,
        "says": (_sentence(action, p, b, why) if not downgraded else
                 "The closest answer is one this desk wrote after the models "
                 "were calibrated. It is shown for a person to confirm: the "
                 "error bound the system closes tickets under was measured on "
                 "the original archive and does not cover it."),
        "features": f,
        "model": f"{b['head']} gate · isotonic-calibrated",
    }


def _pair(p, threshold):
    """
    Two percentages, shown at enough precision to actually differ.

    A ticket at 0.9614 against a threshold of 0.9615 is a real decision made on
    a real difference, and rounding both to whole percent renders it as
    "96% confidence, below the 96% needed" -- a sentence that reads as a
    contradiction and invites the reader to distrust everything around it. So
    the precision is chosen by whether the two collide, rather than fixed.
    """
    for dp in (0, 1, 2, 3):
        a, b = f"{p:.{dp}%}", f"{threshold:.{dp}%}"
        if a != b:
            return a, b
    return f"{p:.4%}", f"{threshold:.4%}"


def _sentence(action, p, b, why):
    """One line a resolver can read, with the number that justifies it."""
    got, need = _pair(p, b["threshold"])
    if action == "auto":
        return (f"Resolved automatically: {got} confidence the archive's fix "
                f"applies, at or above the {need} needed to hold the error rate "
                f"of automated tickets below {b['alpha']:.0%}.")
    head = ("Held for confirmation" if action == "suggest"
            else "Escalated with no answer pre-filled")
    tail = ("; " + "; ".join(w["says"] for w in why)) if why else ""
    return f"{head}: {got} confidence, below the {need} needed{tail}."


def decide(subject="", description="", department=""):
    """
    The whole cascade plus the gate, for one typed ticket.

    Convenience for the prototype and the command line: it runs B1, B2 and B3
    in order -- the cascade is the architecture -- and then the gate over all
    three. Scores the encoder once, because B1 and B3 both need it and loading
    a sentence-transformer twice is the slowest mistake available here.
    """
    from shared.serving import ticket_frame
    from models.classification.predict import predict as p1
    from models.routing.predict import predict as p2
    from models.recommendation.predict import predict as p3

    frame = ticket_frame(subject, description, department)
    b1 = p1(frame=frame)
    b2 = p2(frame=frame, category=b1["proba_vector"])
    b3 = p3(frame=frame, category=b1["label"])
    g = predict(b1, b2, b3, subject=subject, description=description)
    return {"classification": b1, "routing": b2, "recommendation": b3, "gate": g}


def card():
    b = load()
    return {
        "name": "Auto-resolution gate",
        "thesis": "B4",
        "objective": "Objective 5 / RQ5",
        "head": f"{b['head']}, isotonic-calibrated",
        "features": f"{len(b['features'])} uncertainty and agreement signals "
                    f"from B1, B2 and B3",
        "encoder": b["encoder"],
        "classes": 2,
        "metrics": [
            {"label": "ROC-AUC", "value": b.get("roc_auc")},
            {"label": "Calibration error (ECE)", "value": b.get("ece")},
            {"label": f"Automated at risk <= {b['alpha']}",
             "value": b.get("automated_share")},
            {"label": "Realised error rate", "value": b.get("selective_risk")},
        ],
        "note": ("The only model here whose output is an action. Its threshold "
                 "is chosen by a risk-control procedure, so the error rate "
                 f"among automated tickets is bounded at {b['alpha']} with "
                 f"{int((1-b['delta'])*100)}% confidence -- the claim the other "
                 "three cannot make."),
    }


if __name__ == "__main__":
    import sys, json
    r = decide(sys.argv[1] if len(sys.argv) > 1 else "Cannot log into the portal",
               sys.argv[2] if len(sys.argv) > 2 else
               "The student portal rejects my password since Monday.")
    g = r["gate"]
    g.pop("features", None)
    print(json.dumps(g, indent=2, default=str))
