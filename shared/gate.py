"""
The decision to answer, as a model rather than a constant.

Arm B ends with three predictions and three hand-set numbers deciding what to
do with them: ABSTAIN_BELOW = 0.30, RESOLVE_ABOVE = 0.70, DUPLICATE_ABOVE =
0.85. Each was read off a band in Chapter Four, and each has the same two
faults.

The first is that a band rate is not a per-ticket estimate. "0.960 of
retrievals in the 0.70-0.80 band transferred" is an average over that band. It
says nothing about THIS ticket, which may sit at 0.71 with the archive
disagreeing with itself, or at 0.79 with classification, routing and retrieval
all pointing one way. Those two deserve different treatment and a threshold on
similarity cannot give it to them.

The second is that a raw score is not a probability. B2's head is a linear SVM,
so its "confidence" is a softmaxed margin -- a ranking device, as its own
docstring says. B3's is a cosine similarity. Neither is calibrated, so
comparing either against 0.70 is comparing a number to a number, not a belief
to a tolerance.

This module replaces both with one estimate: P(the resolution this system would
apply is the right one | everything the three models said). That is a learned
quantity, it is calibrated against observed outcomes, and a threshold on it
means something -- which is what lets the next part work.

Risk control. Given a calibration set the system has not fitted on, pick the
most permissive threshold whose selective risk is provably below a tolerance
the institution chooses. Not "0.70 looked right" but "at most 5% of what this
closes without a human will be wrong, at 90% confidence". The procedure is
fixed-sequence testing over a Clopper-Pearson upper bound, which is
distribution-free: it assumes the calibration tickets and the live tickets are
exchangeable and nothing else. No normality, no asymptotics, no claim that the
model is well-specified.

What the features are NOT. There is no new text representation here and no new
encoder. Every feature is something the three models already published, plus
whether they agree with each other.

The agreement features were the motivating idea: a ticket whose category, team
and nearest archived problem all point the same way is a recognised problem,
while one where they scatter is novel and belongs to a human. Table 4.25 does
not support that as stated. Agreement alone ranks reliability at an AUC of 0.66
and cannot sustain any automation at a 5% tolerance, while the models' own
confidence reaches 0.97 by itself. Agreement is kept because it still adds to
the full set, but the claim in Chapter Five has to be the measured one: what
carries this decision is how sure the upstream models are, and B1's head is a
cosine k-NN, so its confidence is partly a measure of how densely the archive
surrounds the ticket. That is a more interesting finding than the hypothesis
was, and it is the one the data will defend.
"""
import re

import numpy as np

# ---------------------------------------------------------------------------
# the feature contract
# ---------------------------------------------------------------------------
# Ordered, and the order is load-bearing: the gate is a plain matrix model, so
# training and serving must agree on column meaning. Both paths go through
# build() below for exactly the reason ContextFitter exists -- so there is one
# definition of a feature rather than two that drift.
FEATURES = [
    # what B1 believes about the category
    "cat_top", "cat_margin", "cat_entropy",
    # what B2 believes about the team
    "team_top", "team_margin", "team_entropy",
    # what the archive offers
    "sim_top", "sim_gap", "sim_mean5",
    # how much of the archive stands behind the leading answer
    "evidence", "backing", "n_fixes", "fix_concentration",
    # whether the three models agree -- the contextualisation signal
    "cat_agree", "cat_agree5", "team_agree", "fix_cat_purity",
    # how much the user actually wrote
    "len_tokens",
]

# Retrieval depth the gate reasons over. Matches GROUP_FROM in the
# recommendation model, so "distinct fixes among the top 15" means the same
# thing here as it does on the screen.
DEPTH = 15


# ---------------------------------------------------------------------------
# resolution identity
# ---------------------------------------------------------------------------
# Two resolutions describing the same fix often differ only in a closing line.
# The recommendation model already collapses those on screen with a token-set
# overlap rule; the gate has to collapse them the SAME way or its features
# describe a different list than the resolver is looking at -- "four distinct
# answers" on screen and "nine" in the feature vector. So the rule lives here
# and both call it.
SAME_FIX_ABOVE = 0.80


def _fix_key(text):
    return frozenset(w for w in re.findall(r"[a-z]+", (text or "").lower())
                     if len(w) > 2)


def fix_ids(resolutions):
    """
    Group ids for a ranked list of resolution texts, best first.

    Greedy, first-come: each resolution joins the first earlier group whose
    token set it overlaps by SAME_FIX_ABOVE, else starts its own. Greedy rather
    than clustered because the ranking is already by relevance -- the earliest
    member of a group is the one the resolver would be shown, and a clustering
    that re-chose representatives would show something the ranking did not
    put first.
    """
    keys, ids = [], []
    for text in resolutions:
        k = _fix_key(text)
        hit = None
        for i, prev in enumerate(keys):
            if k and prev and len(k & prev) / max(len(k | prev), 1) >= SAME_FIX_ABOVE:
                hit = i
                break
            if (text or "").strip() and (text or "").strip() == prev:
                hit = i
                break
        if hit is None:
            keys.append(k)
            ids.append(len(keys) - 1)
        else:
            ids.append(hit)
    return ids


def leading(retrieved):
    """
    The answer this system would actually apply, and the evidence behind it.

    Returns (head, group) where head is the highest-ranked retrieved ticket
    carrying the leading resolution and group is every retrieved ticket
    carrying it. Leading means most summed similarity across the tickets
    backing it, not simply the single closest ticket -- Table 4.19 is the
    measurement that chose that, and the gate must be told about the same
    answer the resolver is.

    Exported because the gate's TARGET is defined by it: the label asks whether
    the resolution this returns would have been the right one. Were the label
    and the features to disagree about which answer is leading, the gate would
    be learning to predict the correctness of a fix nobody applies.
    """
    r = list(retrieved)[:DEPTH]
    if not r:
        return None, []
    groups = {}
    for m in r:
        groups.setdefault(m["fix"], []).append(m)
    best = max(groups.values(), key=lambda g: sum(float(m["sim"]) for m in g))
    return best[0], best


def _entropy(p):
    """Shannon entropy normalised to [0, 1], so class count cannot change it."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if p.size <= 1:
        return 0.0
    return float(-(p * np.log(p)).sum() / np.log(len(p)))


def softmax_rows(M):
    """
    Batch softmax for heads that give margins instead of probabilities.

    Mirrors what class_scores() does for a single row. It is here, not
    imported, because serving scores one ticket at a time and training scores
    three thousand, and the two must produce the same numbers.
    """
    M = np.asarray(M, dtype=float)
    M = M - M.max(axis=1, keepdims=True)
    E = np.exp(M)
    return E / np.clip(E.sum(axis=1, keepdims=True), 1e-12, None)


def _top2(p):
    o = np.argsort(-np.asarray(p, dtype=float))
    top = float(p[o[0]])
    second = float(p[o[1]]) if len(o) > 1 else 0.0
    return top, second


def build(cat_proba, cat_label, team_proba, team_label, retrieved, n_tokens):
    """
    One gate feature vector.

    cat_proba / team_proba : the class distributions B1 and B2 published.
    cat_label / team_label : their argmax labels (passed in rather than
                             recomputed, so a caller that overrode a label --
                             an abstaining B2 falling back to first line --
                             gets features describing what will ACTUALLY
                             happen, not what the model would have done).
    retrieved              : up to DEPTH archived tickets, best first, each
                             {"sim", "category", "team", "fix"} where `fix` is
                             a hashable identity for the resolution text.
    n_tokens               : length of the ticket as written.

    Returns a dict keyed by FEATURES. Missing retrieval -- an empty archive, or
    a category filter that matched nothing -- yields zeros rather than an
    exception, because at serving time that is a real state and the gate should
    respond to it by declining, not by crashing.
    """
    f = dict.fromkeys(FEATURES, 0.0)
    f["len_tokens"] = float(np.log1p(max(n_tokens, 0)))

    top, second = _top2(cat_proba)
    f["cat_top"], f["cat_margin"] = top, top - second
    f["cat_entropy"] = _entropy(cat_proba)

    top, second = _top2(team_proba)
    f["team_top"], f["team_margin"] = top, top - second
    f["team_entropy"] = _entropy(team_proba)

    r = list(retrieved)[:DEPTH]
    if not r:
        return f

    sims = [float(m["sim"]) for m in r]
    f["sim_top"] = sims[0]
    f["sim_mean5"] = float(np.mean(sims[:5]))

    # The leading ANSWER, not the leading ticket, and via the shared helper so
    # that the label cannot come to a different conclusion. See leading().
    head, members = leading(r)
    groups = {}
    for m in r:
        groups.setdefault(m["fix"], []).append(m)
    ranked = sorted(groups.values(),
                    key=lambda g: sum(float(x["sim"]) for x in g), reverse=True)

    f["evidence"] = float(sum(float(m["sim"]) for m in members))
    f["backing"] = float(len(members))
    f["n_fixes"] = float(len(ranked))
    f["fix_concentration"] = len(members) / len(r)
    # Gap to the best DIFFERENT answer. Zero when the archive offers only one,
    # which is the archive agreeing with itself and should not read as a tie.
    f["sim_gap"] = sims[0] - (float(ranked[1][0]["sim"]) if len(ranked) > 1 else 0.0)

    f["cat_agree"] = float(head.get("category") == cat_label)
    f["team_agree"] = float(head.get("team") == team_label)
    f["cat_agree5"] = float(np.mean([m.get("category") == cat_label for m in r[:5]]))
    f["fix_cat_purity"] = float(np.mean([m.get("category") == cat_label
                                         for m in members]))
    return f


def matrix(rows):
    """Feature dicts to an array in FEATURES order."""
    return np.array([[r[k] for k in FEATURES] for r in rows], dtype=float)


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------
def brier(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def ece(y, p, bins=10):
    """
    Expected calibration error over EQUAL-MASS bins.

    Equal-width bins are the common choice and are misleading here: the scores
    pile up near 1, so the top bin would hold most of the tickets and the
    middle bins would be nearly empty, and an average weighted by bin
    population would report whatever the top bin happened to do. Equal mass
    puts the same number of tickets in each bin, so every part of the scale is
    examined with the same evidence behind it.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n = len(p)
    if n == 0:
        return 0.0
    order = np.argsort(p)
    total = 0.0
    for chunk in np.array_split(order, min(bins, n)):
        if len(chunk) == 0:
            continue
        total += len(chunk) / n * abs(p[chunk].mean() - y[chunk].mean())
    return float(total)


def reliability(y, p, bins=10):
    """Per-bin (mean predicted, observed rate, n) for the calibration figure."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    out = []
    if len(p) == 0:
        return out
    for chunk in np.array_split(np.argsort(p), min(bins, len(p))):
        if len(chunk) == 0:
            continue
        out.append({"predicted": float(p[chunk].mean()),
                    "observed": float(y[chunk].mean()),
                    "n": int(len(chunk))})
    return out


# ---------------------------------------------------------------------------
# risk control
# ---------------------------------------------------------------------------
def cp_upper(k, n, delta=0.10):
    """
    One-sided Clopper-Pearson upper bound on a binomial rate.

    k errors out of n selected; returns the largest rate consistent with that
    at confidence 1-delta. Exact, not normal-approximate, which matters because
    at a tight tolerance the selected set is small and k is often 0 or 1 --
    precisely where a Wald interval misbehaves.
    """
    from scipy.stats import beta
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    return float(beta.ppf(1 - delta, k + 1, n - k))


def select_threshold(scores, correct, alpha, delta=0.10, grid=None,
                     min_select=20, floor=None):
    """
    The most permissive threshold that is safe both per ticket and in aggregate.

    Selective risk is the error rate AMONG THE SELECTED -- the only rate that
    matters for automation, because the tickets a human still handles are not
    the machine's mistakes to own.

    `floor` is not an optimisation and must be passed for any decision that
    acts on individual tickets. Controlling selective risk alone bounds the
    AVERAGE error over the selected population, and that average can be
    comfortably met while the tickets nearest the threshold are mostly wrong.
    This is not hypothetical: the first version of this had no floor, chose
    0.3055 at alpha=0.05, and the prototype duly announced "resolved
    automatically: 37% confidence" -- auto-closing a ticket the calibrated
    model itself put at better than even odds of being wrong, with the
    aggregate bound still intact because the thousands of near-certain tickets
    paid for it. An aggregate guarantee is the wrong guarantee for an action
    taken one ticket at a time.

    With floor = 1 - alpha the two guarantees compose. The score is calibrated,
    so p is this ticket's own probability of being right; requiring p >= 1 -
    alpha makes every automated ticket individually within tolerance, and the
    search below can then only move the threshold HIGHER if the calibration
    data says the aggregate still is not met -- which is the job calibration
    cannot do for itself, since calibration is estimated and can be wrong.
    Restricting the candidate sequence in advance does not weaken the
    fixed-sequence argument: the sequence is still fixed before any data is
    looked at.

    Procedure. Walk the candidate thresholds from strictest to most permissive.
    At each, bound the selective risk from above with cp_upper and stop at the
    first threshold the bound does not clear; return the last that did. Testing
    a fixed, pre-specified sequence and stopping at the first failure controls
    the family-wise error rate at delta without any correction for how many
    thresholds were tried -- this is the fixed-sequence instance of
    Learn-then-Test (Angelopoulos et al., 2021). Searching the grid for the
    best-looking threshold instead, which is the obvious thing to do, would
    invalidate the guarantee entirely.

    Returns (threshold, diagnostics). A threshold of 1.0 and coverage 0 is a
    real answer: at this tolerance, on this calibration evidence, nothing can
    be automated. The system then refers everything, which is the correct
    behaviour and not a failure.

    One caveat, stated rather than buried: the bound conditions on the number
    selected, treating it as fixed when it is itself random. This is standard
    practice for selective risk and the effect is small at these sample sizes,
    but it is an approximation and the guarantee is asymptotically exact in
    that one respect rather than finite-sample exact.
    """
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct).astype(bool)
    if grid is None:
        # Candidate thresholds at the observed scores, so each step changes the
        # selected set by at least one ticket; a uniform grid would waste most
        # of its steps in regions where no ticket sits.
        grid = np.unique(np.round(scores, 4))
    grid = np.sort(np.asarray(grid, dtype=float))[::-1]   # strict -> permissive
    if floor is not None:
        grid = grid[grid >= floor]
        if len(grid) == 0:
            # Nothing scores high enough to act on alone. A real answer.
            return float(floor), {"selected": 0, "errors": 0,
                                  "empirical_risk": 0.0, "risk_upper_bound": 1.0,
                                  "coverage": 0.0, "tested": 0, "alpha": alpha,
                                  "delta": delta, "floor": floor}

    chosen, diag = 1.0, {"selected": 0, "errors": 0, "empirical_risk": 0.0,
                         "risk_upper_bound": 1.0, "coverage": 0.0,
                         "tested": 0, "alpha": alpha, "delta": delta,
                         "floor": floor}
    for t in grid:
        sel = scores >= t
        n = int(sel.sum())
        diag["tested"] += 1
        if n < min_select:
            # Too few to bound usefully. Not a stop: the sequence has not yet
            # reached a threshold where the hypothesis is testable at all.
            continue
        k = int((~correct[sel]).sum())
        ub = cp_upper(k, n, delta)
        if ub > alpha:
            break
        chosen = float(t)
        diag.update({"selected": n, "errors": k,
                     "empirical_risk": round(k / n, 4),
                     "risk_upper_bound": round(ub, 4),
                     "coverage": round(n / len(scores), 4)})
    return chosen, diag


def risk_coverage(scores, correct, points=25):
    """
    The risk-coverage curve, and the area under it.

    Sweeps the threshold over the score distribution and reports, at each
    coverage level, the error rate among the selected. A gate that ranks its
    own reliability well pushes risk down as coverage falls; a gate that ranks
    it no better than chance traces a flat line at the base error rate. The
    area under the curve is therefore the single number that says whether the
    gate knows anything, independent of where its threshold is set.
    """
    scores = np.asarray(scores, dtype=float)
    correct = np.asarray(correct).astype(bool)
    n = len(scores)
    order = np.argsort(-scores)
    err = (~correct)[order]
    out = []
    for m in np.unique(np.linspace(1, n, points).astype(int)):
        out.append({"coverage": round(m / n, 4),
                    "selective_risk": round(float(err[:m].mean()), 4),
                    "n_selected": int(m)})
    # Trapezoid over coverage, so the number is comparable across corpora.
    cov = np.array([p["coverage"] for p in out])
    rsk = np.array([p["selective_risk"] for p in out])
    aurc = float(np.trapezoid(rsk, cov)) if len(cov) > 1 else float(rsk[0])
    return out, round(aurc, 4)


# ---------------------------------------------------------------------------
# saying why
# ---------------------------------------------------------------------------
# A gate that declines without a reason is worse than no gate: the resolver it
# hands the ticket to learns nothing, and neither does anyone reading the log.
# So each feature carries the direction that means "more reliable" and a phrase
# that reads as a sentence about the ticket.
#
# DIRECTION is +1 where a higher value means the archive's answer is more
# likely to transfer and -1 where it is less. Two features are -1: entropy
# (a flat distribution is an unsure model) and the number of distinct fixes
# (an archive offering nine different answers to one question is an archive
# that does not know either).
DIRECTION = {
    "cat_top": +1, "cat_margin": +1, "cat_entropy": -1,
    "team_top": +1, "team_margin": +1, "team_entropy": -1,
    "sim_top": +1, "sim_gap": +1, "sim_mean5": +1,
    "evidence": +1, "backing": +1, "n_fixes": -1, "fix_concentration": +1,
    "cat_agree": +1, "cat_agree5": +1, "team_agree": +1, "fix_cat_purity": +1,
    "len_tokens": +1,
}

PHRASE = {
    "cat_top": "the category is uncertain ({v:.2f} on the leading one)",
    # Phrased as a measurement rather than a verdict. "Two categories are
    # nearly tied (0.37 apart)" was the first attempt, and 0.37 is not nearly
    # tied -- it only looks small beside the margins on tickets the gate acts
    # on alone. The phrase has to stay true at every value it can take.
    "cat_margin": "the leading category is only {v:.2f} ahead of the next",
    "cat_entropy": "the category prediction is spread across several classes",
    "team_top": "the resolver team is uncertain ({v:.2f} on the leading one)",
    "team_margin": "the leading team is only {v:.2f} ahead of the next",
    "team_entropy": "the routing prediction is spread across several teams",
    "sim_top": "no archived ticket is close (best similarity {v:.2f})",
    "sim_gap": "the next-best answer is nearly as close ({v:.2f} behind)",
    "sim_mean5": "the five closest archived tickets average only {v:.2f}",
    "evidence": "little of the archive stands behind the leading answer",
    "backing": "only {v:.0f} archived ticket(s) carry the leading answer",
    "n_fixes": "the archive offers {v:.0f} different answers to this question",
    "fix_concentration": "the archive is split rather than agreeing on one fix",
    "cat_agree": "the closest archived ticket is in a different category",
    "cat_agree5": "the closest archived tickets are mostly in other categories",
    "team_agree": "the closest archived ticket was handled by another team",
    "fix_cat_purity": "the tickets behind the leading answer span categories",
    "len_tokens": "there is less text here than in the tickets it resolves alone",
}


def reasons(features, reference, limit=3):
    """
    Why this ticket is less reliable than the ones the gate acts on alone.

    `reference` holds the mean and standard deviation of each feature over the
    calibration tickets that WERE auto-resolved and were right -- the
    population this ticket is being compared against. Each feature is scored by
    how far it falls on the wrong side of that mean, in standard deviations,
    and the worst few are named.

    Derived from the data rather than written by hand, which matters: a list of
    hand-authored rules would drift from the model the moment either changed,
    and would amount to a second, unmeasured gate explaining the first.

    Note what this is and is not. It explains the ticket's position relative to
    the automated population; it is not an attribution of the model's decision.
    A feature named here is unusual, which is why the ticket was held back, but
    the gate is a forest over correlated features and no claim is made that
    this feature alone moved it.
    """
    mean = np.asarray(reference["mean"], dtype=float)
    sd = np.clip(np.asarray(reference["sd"], dtype=float), 1e-6, None)
    out = []
    for i, name in enumerate(FEATURES):
        z = (float(features[name]) - mean[i]) / sd[i] * DIRECTION[name]
        if z < -0.5:          # at least half a deviation to the wrong side
            out.append((z, name, PHRASE[name].format(v=float(features[name]))))
    out.sort()
    return [{"feature": n, "z": round(z, 2), "says": t} for z, n, t in out[:limit]]
