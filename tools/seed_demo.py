"""
Put a few tickets in the queue so it has something to show.

An empty queue is a bad first slide: the per-team table, the hand-off list and
the reassignment rate all need tickets before any of them says anything. This
submits a handful and works some of them, so the views have a shape when they
first come up.

Every category and team here is produced by running the actual models, not
written in by hand. The referrals and resolutions are chosen, because a
resolver chooses those -- that is the whole argument of Chapter Five. What this
does NOT do is invent a verdict: if the router abstains on a ticket, the ticket
goes to the first line exactly as it would in use, and the queue shows that.

    python -m tools.seed_demo          add the demonstration tickets
    python -m tools.seed_demo --reset  empty the queue first

The tickets are realistic for a Kenyan university ICT desk, and are examples,
not records of anything that happened.
"""
import argparse
import os
import sys

from shared import db
from shared.paths import RESULTS

TICKETS = [
    ("Cannot log into the student portal",
     "Since Monday the portal rejects my password. I have reset it twice and "
     "the new password is also rejected. My registration number is on file."),
    ("Projector not switching on in Hall 3",
     "The ceiling projector in engineering lecture hall 3 shows no power light. "
     "The cable is connected and the socket works with a laptop charger."),
    ("No wifi on the second floor of the library",
     "There has been no connection on the second floor of the main library "
     "since this morning. It affects everyone working there, not just me."),
    ("Missing units on my transcript",
     "Two units I completed last semester are not showing on my transcript in "
     "the student records portal. They are BIT 301 and BIT 305, semester 2."),
    ("Cannot upload course materials to eLearning",
     "The e-learning platform rejects my lecture notes when I attach them to "
     "the course page. It says the file is too large, but it is 4 MB."),
    ("Email quota full",
     "My staff mailbox will not send anything. It says the quota is full and I "
     "have already deleted what I can."),
    ("Cannot login",
     "It keeps failing since morning. Please help."),
]

# What a resolver did next. Left out of a ticket means it is still open, which
# a real queue is mostly made of.
# "onward" means refer to the model's runner-up rather than to a team named
# here. Naming one risks naming the team the model already chose, which refer()
# correctly refuses as a no-op -- and then the hand-off panel and the
# reassignment rate have nothing in them, which is the one thing this exists to
# avoid. The runner-up is also what a resolver passing a ticket on would
# plausibly reach for.
WORKED = {
    1: ("resolve", "Replaced the projector power supply unit."),
    2: ("refer", "onward"),
    3: ("refer", "onward"),
    5: ("resolve", "Raised the mailbox quota and archived mail older than a year."),
}


def _next_team(routing, current):
    """The highest-ranked team that is not the one already holding the ticket."""
    for entry in routing.get("ranked", []):
        if entry["label"] != current:
            return entry["label"]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reset", action="store_true",
                    help="delete the existing queue before seeding")
    args = ap.parse_args()

    if args.reset:
        for suffix in ("", "-wal", "-shm"):
            path = os.path.join(RESULTS, "helpdesk.db" + suffix)
            if os.path.exists(path):
                os.remove(path)
        print("  queue emptied")

    try:
        from models.classification.predict import predict as p1
        from models.routing.predict import predict as p2
        from shared.serving import ticket_frame
    except Exception as e:
        sys.exit(f"  could not load the models: {e}\n"
                 f"  run `make export` first.")

    print(f"\n  submitting {len(TICKETS)} tickets\n")
    opened = []
    for subject, description in TICKETS:
        frame = ticket_frame(subject, description)
        cat = p1(frame=frame)
        routing = p2(frame=frame, category=cat.pop("proba_vector"))

        # The same rule the intake uses: below the threshold the model has
        # declined to choose, and the ticket goes to the first line rather
        # than to a specialist team on the strength of a score the model
        # itself called too weak.
        abstained = bool(routing.get("abstain"))
        team = routing.get("first_line") if abstained else routing["label"]

        row = db.open_ticket(subject=subject, description=description, arm="B",
                             category=cat["label"], team=team,
                             confidence=routing.get("confidence"),
                             actor="demo")
        db.note(row["id"], "suggested", actor="model", to_team=team,
                category=cat["label"], confidence=routing.get("confidence"),
                detail=(f"abstained at {routing.get('confidence')} -- would have "
                        f"said {routing['label']}") if abstained else None)
        opened.append((row, routing))
        flag = "  (abstained -> first line)" if abstained else ""
        print(f"    {row['ref']}  {team}{flag}")

    print()
    for i, (action, value) in WORKED.items():
        if i >= len(opened):
            continue
        row, routing = opened[i]
        if action == "refer":
            target = value
            if target == "onward":
                target = _next_team(routing, row["team"])
            if not target:
                print(f"    {row['ref']}  no other team to refer to")
                continue
            after = db.refer(row["id"], target, actor="demo",
                             detail="referred from the queue")
            # refer() refuses a move to the team already holding it, so say
            # what happened rather than claiming a hand-off that did not occur.
            if after and after["hops"] > row["hops"]:
                print(f"    {row['ref']}  referred to {target}")
            else:
                print(f"    {row['ref']}  already with {target}, not referred")
        else:
            db.resolve(row["id"], value, actor="demo")
            print(f"    {row['ref']}  resolved")

    s = db.stats()
    print(f"\n  {s['total']} tickets · {s['open']} open · {s['resolved']} resolved"
          f" · reassignment {s['reassignment_rate']:.1%}\n")


if __name__ == "__main__":
    main()
