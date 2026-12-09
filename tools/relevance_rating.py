"""
The relevance-rating instrument: how `latent_problem_id` is obtained for REAL
tickets, which no help desk database records.

Why this exists
---------------
Every retrieval and auto-resolution result in Chapter Four rests on one field,
`latent_problem_id`, and on one definition: a retrieved resolution is correct
when the archived ticket carrying it shares the query's underlying problem.
On the synthetic corpus that field is free, because the generator created the
problems before it wrote the tickets. On an authorised osTicket export it does
not exist and cannot be derived from any column: osTicket records which help
topic a ticket was filed under, not which tickets are the same problem as each
other.

This matters more than the extract itself. B1 trains on Category and B2 on
Assigned Team, both of which a real export carries, so both transfer unchanged.
But B3 cannot be EVALUATED and B4 cannot be TRAINED without this field -- B4's
target variable is literally `head["pid"] == true_pid[i]`
(models/autoresolve/pipeline.py). Obtaining real tickets is therefore necessary
and not sufficient, and this instrument is what closes the gap.

Slide 18 of the approved proposal already specifies the method: "Relevant =
same category and same underlying problem. A sample is rated by 2-3 support
staff (Cohen's kappa)." This implements exactly that, as Instrument 1 of
Section 3.8.1.

The one methodological choice worth defending
---------------------------------------------
Staff are asked to GROUP tickets, not to score pairs. Grouping is far cheaper:
grouping n tickets yields a judgement on all n(n-1)/2 pairs, whereas scoring
pairs one at a time yields one judgement each. 400 grouped tickets produce
79,800 labelled pairs; 400 scored pairs produce 400.

Agreement is then measured on the PAIRS rather than on the group labels, which
is both necessary and convenient. Necessary, because raters invent their own
labels -- two raters can produce an identical partition and agree on nothing
nominally, so a kappa computed over labels is meaningless. Convenient, because
"are these two tickets the same problem?" is a binary judgement, which gives a
legitimate 2x2 table, an ordinary Cohen's kappa for each pair of raters, and
Fleiss' kappa across all of them. It is also precisely the judgement the model
is being trained to make.

The sample must be CLOSED
-------------------------
The label for a query is "does the retrieved ticket share my problem", so both
the query and whatever it retrieves must be inside the rated sample. A sample
drawn as scattered individual tickets leaves most retrievals unlabelled. So
`sample` draws whole help-topic slices by default: every ticket of the selected
topics, within the selected period. Inside that slice the archive is complete
and every label is computable.

Usage
-----
    # 1. validate the instrument where the answer is already known
    python -m tools.relevance_rating validate

    # 2. draw the sample and write one sheet per rater
    python -m tools.relevance_rating sample --raters 3 --size 400

    # 3. staff fill in the problem_group column, then:
    python -m tools.relevance_rating agreement
    python -m tools.relevance_rating build
"""
import os
import sys
import json
import argparse
import itertools
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RAW = os.path.join(ROOT, "data", "raw")
RATING = os.path.join(ROOT, "data", "rating")
SEED = 42

SHEET_NOTE = (
    "Put tickets that are THE SAME UNDERLYING PROBLEM in the same group. "
    "Use any short label you like (A, B, C or 'wifi hostel', 'password reset') "
    "-- your labels do not need to match the other raters', only your grouping "
    "does. Leave problem_group blank for a ticket you cannot judge."
)


# ==========================================================================
# Pair-level representation
# ==========================================================================
def pairs_from_groups(ids, groups):
    """
    One rater's partition, as a judgement on every pair.

    Returns {(id_a, id_b): True/False} over all pairs where the rater labelled
    both tickets, with the key ordered so two raters' dictionaries are directly
    comparable. Pairs involving a blank are omitted rather than guessed.
    """
    lab = {i: str(g).strip() for i, g in zip(ids, groups) if str(g).strip()}
    known = sorted(lab)
    out = {}
    for a, b in itertools.combinations(known, 2):
        out[(a, b)] = lab[a] == lab[b]
    return out


def cohen_kappa(x, y):
    """
    Cohen's kappa for two raters on the same binary pairs.

    Computed directly rather than through sklearn so the 2x2 table can be
    reported alongside it: with grouping data the two categories are extremely
    unbalanced -- almost every pair is 'different problem' -- and a high kappa
    on such data deserves its contingency table shown next to it.
    """
    both = sorted(set(x) & set(y))
    if not both:
        return None, {}
    a = np.array([x[p] for p in both])
    b = np.array([y[p] for p in both])
    n = len(both)
    po = float((a == b).mean())
    pa_t, pb_t = a.mean(), b.mean()
    pe = float(pa_t * pb_t + (1 - pa_t) * (1 - pb_t))
    k = (po - pe) / (1 - pe) if pe < 1 else 1.0
    table = {
        "both same": int((a & b).sum()),
        "both different": int((~a & ~b).sum()),
        "first same only": int((a & ~b).sum()),
        "second same only": int((~a & b).sum()),
    }
    return float(k), {"n pairs": n, "observed agreement": round(po, 4),
                      "expected agreement": round(pe, 4), **table}


def fleiss_kappa(raters):
    """Fleiss' kappa over the pairs every rater judged."""
    common = sorted(set.intersection(*[set(r) for r in raters])) if raters else []
    if not common or len(raters) < 2:
        return None, 0
    m = len(raters)
    # counts of "same" per pair
    same = np.array([sum(1 for r in raters if r[p]) for p in common], dtype=float)
    diff = m - same
    n = len(common)
    p_same = same.sum() / (n * m)
    p_diff = 1 - p_same
    pe = p_same ** 2 + p_diff ** 2
    pi = (same * (same - 1) + diff * (diff - 1)) / (m * (m - 1))
    po = float(pi.mean())
    k = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return float(k), n


# ==========================================================================
# Consensus
# ==========================================================================
def consensus_groups(raters, ids):
    """
    Majority vote on each pair, then connected components.

    A pair is 'same problem' when more than half the raters who judged it said
    so. Components are then grown over those edges, which is simple and
    defensible but can CHAIN: if A~B and B~C are both carried while A~C is not,
    all three land in one group anyway. The chain rate is returned rather than
    hidden, because it is the honest measure of how far the consensus partition
    departs from the raters' own pairwise judgements.
    """
    votes = defaultdict(lambda: [0, 0])          # pair -> [same, total]
    for r in raters:
        for p, v in r.items():
            votes[p][1] += 1
            if v:
                votes[p][0] += 1
    edges = {p for p, (s, t) in votes.items() if t and s * 2 > t}

    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)

    seen, comp = set(), {}
    gid = 0
    for i in sorted(ids):
        if i in seen:
            continue
        stack, members = [i], []
        seen.add(i)
        while stack:
            cur = stack.pop()
            members.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        gid += 1
        for mm in members:
            comp[mm] = f"P{gid:03d}"

    # how often two tickets share a consensus group although the raters' own
    # majority said they were different problems
    chained = same_group = 0
    for a, b in itertools.combinations(sorted(comp), 2):
        if comp[a] == comp[b]:
            same_group += 1
            if (a, b) not in edges:
                chained += 1
    rate = (chained / same_group) if same_group else 0.0
    return comp, {"groups": gid, "majority edges": len(edges),
                  "pairs sharing a group": same_group,
                  "of those, reached only by chaining": chained,
                  "chain rate": round(rate, 4)}


# ==========================================================================
# validate -- does the instrument recover a partition that IS known?
# ==========================================================================
def cmd_validate(args):
    """
    Run the whole instrument against the synthetic corpus, where the true
    partition is known, using simulated raters who are right a stated fraction
    of the time.

    This is what justifies spending staff time: it shows the pair-level kappa
    and the consensus reconstruction behave as claimed BEFORE anyone is asked
    to group 400 real tickets. If the consensus cannot recover a partition that
    exists, the method is wrong and no amount of rater effort fixes it.
    """
    gt = pd.read_csv(os.path.join(RAW, "ground_truth_problem_ids.csv"), dtype=str)
    rng = np.random.default_rng(SEED)
    size = min(args.size, len(gt))
    take = gt.sample(size, random_state=SEED).reset_index(drop=True)
    ids = take["Ticket ID"].tolist()
    truth = dict(zip(ids, take["latent_problem_id"]))
    labels = sorted(set(truth.values()))

    print(f"  {size} tickets, {len(labels)} true problems")
    print(f"  simulating {args.raters} raters at {args.accuracy:.0%} accuracy\n")

    raters = []
    for r in range(args.raters):
        noisy = {}
        for i in ids:
            if rng.random() < args.accuracy:
                noisy[i] = truth[i]
            else:                                 # misfile into another problem
                noisy[i] = labels[int(rng.integers(len(labels)))]
        raters.append(pairs_from_groups(ids, [noisy[i] for i in ids]))

    truth_pairs = pairs_from_groups(ids, [truth[i] for i in ids])

    print("  pairwise Cohen's kappa between raters")
    for (a, b) in itertools.combinations(range(len(raters)), 2):
        k, t = cohen_kappa(raters[a], raters[b])
        print(f"    rater {a+1} vs rater {b+1}   kappa {k:.4f}   "
              f"({t['n pairs']:,} pairs, observed {t['observed agreement']:.4f})")
    fk, n = fleiss_kappa(raters)
    print(f"    Fleiss across all {len(raters)}   kappa {fk:.4f}   ({n:,} pairs)")

    comp, diag = consensus_groups(raters, ids)
    print("\n  consensus reconstruction")
    for key, v in diag.items():
        print(f"    {key:38s} {v}")

    cons_pairs = pairs_from_groups(ids, [comp[i] for i in ids])
    k, t = cohen_kappa(cons_pairs, truth_pairs)
    print(f"\n  consensus vs the TRUE partition   kappa {k:.4f}")
    for key in ("both same", "both different", "first same only", "second same only"):
        print(f"    {key:38s} {t[key]:,}")
    print(f"\n  true problems {len(labels)}  ->  consensus groups {diag['groups']}")
    verdict = ("the instrument recovers a known partition"
               if k >= 0.80 else
               "WEAK -- the consensus does not recover the known partition; "
               "raise rater accuracy or sample within fewer help topics")
    print(f"\n  {verdict}")
    return k


# ==========================================================================
# sample / agreement / build
# ==========================================================================
def _text(d):
    s = d["Subject"].fillna("").astype(str).str.strip()
    b = d["Description"].fillna("").astype(str).str.strip()
    return (s + " -- " + b).str.replace(r"\s+", " ", regex=True).str.slice(0, 400)


def cmd_sample(args):
    """Draw a closed sample and write one blank sheet per rater."""
    src = os.path.join(RAW, "osticket_export.csv")
    d = pd.read_csv(src, dtype=str).fillna("")
    d = d[d["Resolution Notes"].str.strip() != ""]

    if args.topics:
        want = [t.strip() for t in args.topics.split(",")]
        d = d[d["Category"].isin(want)]
        how = f"help topics {want}"
    else:
        # whole slices, largest first, until the size budget is met -- so the
        # sample is closed within the topics it covers
        order = d["Category"].value_counts().index.tolist()
        keep, n = [], 0
        for c in order:
            k = int((d["Category"] == c).sum())
            if n and n + k > args.size:
                continue
            keep.append(c)
            n += k
            if n >= args.size:
                break
        d = d[d["Category"].isin(keep)]
        how = f"{len(keep)} whole help topic(s): {keep}"

    if len(d) > args.size:
        d = d.sample(args.size, random_state=SEED)
    d = d.sort_values("Created").reset_index(drop=True)

    os.makedirs(RATING, exist_ok=True)
    sheet = pd.DataFrame({
        "Ticket ID": d["Ticket ID"],
        "Created": d["Created"],
        "Help topic": d["Category"],
        "Ticket": _text(d),
        "problem_group": "",
    })
    for r in range(1, args.raters + 1):
        p = os.path.join(RATING, f"rater_{r}.csv")
        if os.path.exists(p) and not args.force:
            print(f"  [skip] {p} exists -- pass --force to overwrite")
            continue
        sheet.to_csv(p, index=False)
        print(f"  wrote {p}")
    with open(os.path.join(RATING, "INSTRUCTIONS.txt"), "w") as f:
        f.write(SHEET_NOTE + "\n")
    print(f"\n  {len(sheet)} tickets, drawn as {how}")
    print(f"  pairs each rater will implicitly judge: "
          f"{len(sheet)*(len(sheet)-1)//2:,}")
    print(f"\n  {SHEET_NOTE}")


def _load_sheets():
    if not os.path.isdir(RATING):
        sys.exit(f"no rating sheets: run `sample` first ({RATING})")
    files = sorted(f for f in os.listdir(RATING) if f.startswith("rater_")
                   and f.endswith(".csv"))
    if not files:
        sys.exit(f"no rater_*.csv in {RATING}")
    sheets, ids = [], None
    for f in files:
        d = pd.read_csv(os.path.join(RATING, f), dtype=str).fillna("")
        filled = int((d["problem_group"].str.strip() != "").sum())
        print(f"  {f:16s} {filled}/{len(d)} tickets grouped, "
              f"{d['problem_group'].str.strip().nunique()} distinct groups")
        if filled == 0:
            print(f"    [skip] nothing filled in")
            continue
        sheets.append((f, d))
        ids = d["Ticket ID"].tolist() if ids is None else ids
    if not sheets:
        sys.exit("no sheet has been filled in yet")
    return sheets, ids


def cmd_agreement(args):
    sheets, ids = _load_sheets()
    raters = [pairs_from_groups(d["Ticket ID"], d["problem_group"])
              for _, d in sheets]
    names = [f for f, _ in sheets]
    print("\n  pairwise Cohen's kappa")
    rows = []
    for (a, b) in itertools.combinations(range(len(raters)), 2):
        k, t = cohen_kappa(raters[a], raters[b])
        if k is None:
            continue
        print(f"    {names[a]} vs {names[b]}   kappa {k:.4f}   "
              f"({t['n pairs']:,} pairs, observed {t['observed agreement']:.4f}, "
              f"both-same {t['both same']:,})")
        rows.append({"Rater A": names[a], "Rater B": names[b],
                     "Cohen kappa": round(k, 4), **t})
    if len(raters) > 2:
        fk, n = fleiss_kappa(raters)
        print(f"    Fleiss across all {len(raters)}   kappa {fk:.4f}   ({n:,} pairs)")
        rows.append({"Rater A": "all", "Rater B": "all",
                     "Cohen kappa": None, "Fleiss kappa": round(fk, 4),
                     "n pairs": n})
    out = os.path.join(RATING, "agreement.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n  wrote {out}")
    print("  Landis & Koch: >0.80 almost perfect, 0.61-0.80 substantial, "
          "0.41-0.60 moderate")


def cmd_build(args):
    sheets, ids = _load_sheets()
    raters = [pairs_from_groups(d["Ticket ID"], d["problem_group"])
              for _, d in sheets]
    comp, diag = consensus_groups(raters, ids)
    print("\n  consensus")
    for k, v in diag.items():
        print(f"    {k:38s} {v}")

    first = sheets[0][1]
    out = pd.DataFrame({
        "Ticket ID": first["Ticket ID"],
        "latent_problem_id": [comp.get(i, "") for i in first["Ticket ID"]],
        # kept so the file matches the schema analysis/preprocess.py merges;
        # neither column is read by any model (verified), so the help topic
        # stands in for the category and the context flag is left unset.
        "had_context": "",
        "true_category": first["Help topic"],
    })
    dst = args.out or os.path.join(RATING, "ground_truth_problem_ids.csv")
    out.to_csv(dst, index=False)
    print(f"\n  wrote {dst}  ({out['latent_problem_id'].nunique()} problems "
          f"over {len(out)} tickets)")
    print(f"\n  To use it: copy over data/raw/ground_truth_problem_ids.csv and")
    print(f"  restrict data/raw/osticket_export.csv to these {len(out)} tickets,")
    print(f"  so the archive is closed and every label is computable. Then")
    print(f"  re-run `make all`.")
    if diag["chain rate"] > 0.20:
        print(f"\n  [WARN] chain rate {diag['chain rate']:.2f}: more than a fifth")
        print(f"  of co-grouped pairs were joined transitively rather than by a")
        print(f"  majority. Report this, and consider rating within one help")
        print(f"  topic at a time so groups cannot bridge across topics.")


# ==========================================================================
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="prove the method on the synthetic corpus")
    v.add_argument("--size", type=int, default=400)
    v.add_argument("--raters", type=int, default=3)
    v.add_argument("--accuracy", type=float, default=0.85,
                   help="fraction of tickets each simulated rater files correctly")
    v.set_defaults(fn=cmd_validate)

    s = sub.add_parser("sample", help="draw a closed sample, write rater sheets")
    s.add_argument("--size", type=int, default=400)
    s.add_argument("--raters", type=int, default=3)
    s.add_argument("--topics", default="", help="comma-separated help topics")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_sample)

    a = sub.add_parser("agreement", help="Cohen / Fleiss kappa on the pairs")
    a.set_defaults(fn=cmd_agreement)

    b = sub.add_parser("build", help="emit ground_truth_problem_ids.csv")
    b.add_argument("--out", default="")
    b.set_defaults(fn=cmd_build)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    main()
