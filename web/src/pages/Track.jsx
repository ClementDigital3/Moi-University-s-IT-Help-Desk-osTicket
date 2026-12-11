import { useCallback, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import Button from "../components/Button.jsx";
import StatusPill from "../components/StatusPill.jsx";
import { getTicket } from "../lib/api.js";

/**
 * What the requester is told happened to their ticket.
 *
 * Not the staff thread. The event trail the help desk shows carries routing
 * scores, gate confidences and which model proposed what; that is internal,
 * and putting it on this side of the system would be a different page
 * pretending to be this one. These are the same events, described in terms of
 * what happened to the request.
 *
 * Any event kind not named here is not shown -- so a new internal event type
 * cannot leak onto the requester's page by being added to the database.
 */
const PUBLIC = {
  opened: "You submitted this ticket",
  suggested: "Categorised and routed",
  suggested_fix: "A possible answer was found",
  auto_resolved: "Answered from a previous case",
  escalated: "Passed to a person",
  referred: "Moved to another team",
  resolved: "Resolved",
  reopened: "Reopened",
  duplicate: "Closed as a duplicate of an earlier ticket",
  assigned: "Assigned",
};

const when = (s) => (s || "").replace("T", " ").slice(0, 16);

export default function Track() {
  const [params, setParams] = useSearchParams();
  const given = params.get("ref") ?? "";
  const [ref, setRef] = useState(given);
  const [state, setState] = useState({ status: "idle" });

  const look = useCallback(async (value) => {
    const wanted = value.trim();
    if (!wanted) return;
    setState({ status: "loading" });
    const d = await getTicket(wanted);
    if (!d || d.error || !d.ticket) {
      setState({
        status: "missing",
        message:
          d?.error ??
          "We have no ticket with that number. Check the number and try again.",
      });
      return;
    }
    setState({ status: "found", data: d });
  }, []);

  // A link from the submission page, or a pasted URL, opens on the ticket
  // rather than on an empty box the requester has to retype their number into.
  useEffect(() => {
    if (given) {
      setRef(given);
      look(given);
    }
  }, [given, look]);

  function onSubmit(e) {
    e.preventDefault();
    setParams(ref.trim() ? { ref: ref.trim() } : {});
    look(ref);
  }

  return (
    <div className="band py-s7">
      <div className="mx-auto max-w-read">
        <h1 className="text-3xl font-bold tracking-[-0.022em] text-ink">
          Check a ticket
        </h1>
        <p className="mt-s2 max-w-[62ch] text-lg leading-[1.55] text-ink-2">
          Enter the ticket number you were given when you submitted.
        </p>

        <form
          onSubmit={onSubmit}
          className="mt-s5 max-w-[520px] rounded-lg border border-line bg-surface p-s5 shadow-card"
        >
          <label className="label" htmlFor="ref">
            Ticket number
          </label>
          <input
            id="ref"
            className="field"
            placeholder="MU-0001"
            autoComplete="off"
            value={ref}
            onChange={(e) => setRef(e.target.value)}
          />
          <Button className="mt-s4" onClick={onSubmit}>
            Check it
          </Button>
        </form>

        <div className="mt-s6">
          {state.status === "loading" && (
            <p className="text-md text-ink-3">Looking up {ref}…</p>
          )}
          {state.status === "missing" && (
            <p className="rounded-lg border border-warn-line bg-warn-bg p-s4 text-base text-ink">
              {state.message}
            </p>
          )}
          {state.status === "found" && <Ticket d={state.data} />}
        </div>
      </div>
    </div>
  );
}

function Ticket({ d }) {
  const t = d.ticket;
  const events = (d.events ?? []).filter((e) => PUBLIC[e.kind]);

  return (
    <article className="rounded-lg border border-line bg-surface p-s5 shadow-card">
      <div className="flex flex-wrap items-center gap-s3">
        <StatusPill status={t.status} />
        <span className="font-mono text-md text-ink-2">{t.ref}</span>
        <span className="text-sm text-ink-3">opened {when(t.opened_at)}</span>
      </div>

      <h2 className="mt-s3 text-xl font-semibold leading-[1.3] text-ink">
        {t.subject || "(no subject)"}
      </h2>
      <p className="mt-s2 text-base leading-[1.6] text-ink-2">{t.description}</p>

      {t.resolution ? (
        <section className="mt-s5 rounded-lg border border-good-line bg-good-bg p-s4">
          <h3 className="text-xs font-bold uppercase tracking-[.095em] text-good-ink">
            Resolution
          </h3>
          <div className="mt-s3 rounded border border-line bg-surface p-s4 text-base leading-[1.6] text-ink">
            {t.resolution}
          </div>
          <p className="mt-s3 text-md leading-[1.55] text-ink-2">
            If this did not fix it, contact the ICT desk and quote {t.ref} — the
            ticket will be reopened.
          </p>
        </section>
      ) : (
        <p className="mt-s5 rounded-lg border border-warn-line bg-warn-bg p-s4 text-base text-ink">
          This ticket is with <b>{t.team ?? "the support team"}</b>.
        </p>
      )}

      <ol className="mt-s5 grid gap-s2">
        {events.map((e) => (
          <li
            key={`${e.kind}-${e.at}-${e.id ?? ""}`}
            className="flex items-baseline gap-s3 rounded-sm border border-line bg-plane px-s3 py-s2 text-md text-ink-2"
          >
            <span>{PUBLIC[e.kind]}</span>
            <span className="ml-auto whitespace-nowrap text-xs tabular-nums text-ink-3">
              {when(e.at)}
            </span>
          </li>
        ))}
      </ol>
    </article>
  );
}
