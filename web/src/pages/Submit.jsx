import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import Button from "../components/Button.jsx";
import Icon from "../components/Icon.jsx";
import { submitTicket, getReady } from "../lib/api.js";
import { PATHS } from "../config/routes.js";

const STEPS = [
  "Your ticket is read and categorised as soon as you submit it.",
  "If this problem has been solved before and the answer is one we can stand behind, you get it straight away.",
  "If not, it goes to the team that handles this kind of problem, and a person takes it from there.",
  "Keep your ticket number. You can check on it at any time.",
];

/**
 * Open a ticket.
 *
 * What a requester sees here is deliberately not what the staff pages show:
 * no confidence figures, no model names, no routing scores. Someone reporting
 * that the wifi is down is not an audience for a calibrated probability. They
 * get a number, a plain answer where the system has one, and somewhere to
 * check back.
 */
export default function Submit() {
  const [form, setForm] = useState({ requester: "", subject: "", description: "" });
  const [sending, setSending] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [warming, setWarming] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const resultRef = useRef(null);

  // The models take about a minute to warm after the service starts, and a
  // ticket sent during that window waits for them. Knowing which it is turns
  // a page that looks broken into a page that is merely busy.
  useEffect(() => {
    let live = true;
    const poll = async () => {
      const r = await getReady();
      if (!live) return;
      const notReady = r && !r.error && r.state !== "ready";
      setWarming(Boolean(notReady));
      if (notReady) setTimeout(poll, 2000);
    };
    poll();
    return () => {
      live = false;
    };
  }, []);

  useEffect(() => {
    if (!sending) return undefined;
    const started = Date.now();
    const id = setInterval(
      () => setElapsed(Math.round((Date.now() - started) / 1000)),
      1000
    );
    return () => clearInterval(id);
  }, [sending]);

  const set = (key) => (e) => setForm({ ...form, [key]: e.target.value });

  async function onSubmit(e) {
    e.preventDefault();
    if (!form.subject.trim() && !form.description.trim()) {
      setError("Please describe the problem before submitting.");
      return;
    }
    setError("");
    setSending(true);
    setElapsed(0);
    const d = await submitTicket({
      subject: form.subject.trim(),
      description: form.description.trim(),
      requester: form.requester.trim() || "requester",
    });
    setSending(false);

    if (!d || d.error) {
      setError(d?.error ?? "The ticket could not be submitted. Please try again.");
      return;
    }
    setResult(d);
    setForm({ ...form, subject: "", description: "" });
    resultRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  return (
    <div className="band py-s7">
      <div className="mx-auto max-w-read">
        <h1 className="text-3xl font-bold tracking-[-0.022em] text-ink">
          Open a ticket
        </h1>
        <p className="mt-s2 max-w-[62ch] text-lg leading-[1.55] text-ink-2">
          Tell us what is wrong, in your own words. You do not need to know which
          team handles it — that is worked out from what you write.
        </p>

        <div className="mt-s6 grid grid-cols-1 items-start gap-s5 lg:grid-cols-[minmax(0,1fr)_300px]">
          <form
            onSubmit={onSubmit}
            className="rounded-lg border border-line bg-surface p-s5 shadow-card"
          >
            <label className="label" htmlFor="requester">
              Your name or registration number
            </label>
            <input
              id="requester"
              className="field"
              autoComplete="name"
              placeholder="e.g. J. Kiprop, or SC/2019/0184"
              value={form.requester}
              onChange={set("requester")}
            />

            <label className="label mt-s4" htmlFor="subject">
              What is the problem, in one line?
            </label>
            <input
              id="subject"
              className="field"
              placeholder="e.g. Cannot log in to the student portal"
              value={form.subject}
              onChange={set("subject")}
            />

            <label className="label mt-s4" htmlFor="description">
              Describe it
            </label>
            <textarea
              id="description"
              className="field min-h-[132px]"
              placeholder="When did it start? What were you doing? What have you already tried?"
              value={form.description}
              onChange={set("description")}
            />

            <Button
              className="mt-s4 w-full sm:w-auto"
              disabled={sending}
              onClick={onSubmit}
            >
              {sending ? "Submitting…" : "Submit the ticket"}
            </Button>

            {(sending || warming || error) && (
              <p
                className={`mt-s3 text-md ${error ? "text-bad-ink" : "text-ink-3"}`}
                role={error ? "alert" : "status"}
              >
                {error ||
                  (sending && elapsed >= 4
                    ? `Still working (${elapsed}s). The first ticket after the service starts takes about a minute; after that it is about a second.`
                    : sending
                      ? "Submitting…"
                      : "The models are still warming up. The first ticket will wait for them — about a minute — then it is about a second each.")}
              </p>
            )}
          </form>

          <aside className="rounded-lg border border-line bg-surface p-s5">
            <h2 className="text-xs font-bold uppercase tracking-[.095em] text-ink-3">
              What happens next
            </h2>
            <ol className="mt-s3 grid gap-s3">
              {STEPS.map((step, i) => (
                <li key={step} className="flex gap-s3 text-md leading-[1.5] text-ink-2">
                  <span className="flex size-6 shrink-0 items-center justify-center rounded-pill bg-accent-soft text-sm font-bold text-accent-soft-ink">
                    {i + 1}
                  </span>
                  <span>{step}</span>
                </li>
              ))}
            </ol>
          </aside>
        </div>

        <div ref={resultRef}>{result && <Outcome d={result} />}</div>
      </div>
    </div>
  );
}

/** What came back: either an answer, or the team it went to. */
/**
 * The route the ticket actually took, in the order it took it.
 *
 * What is deliberately NOT here: confidences, model names, team scores. The
 * requester is shown the JOURNEY, not the models' opinion of themselves --
 * the same policy the tracking page applies to the event trail, and for the
 * same reason. "Sent to the first line because this could be one of several
 * teams" is the honest version of an abstention at 0.25; printing 0.25 would
 * be telling someone a number they cannot act on and inviting them to argue
 * with it.
 */
function Journey({ d }) {
  const tri = d.triage ?? {};
  const t = d.ticket ?? {};
  const r = tri.routing ?? {};
  const g = tri.gate ?? {};
  const backed = g.backed_by ?? 0;

  const steps = [
    {
      title: "Read and categorised",
      body: `Understood as ${t.category ?? "a support request"}.`,
    },
    {
      title: "Sent to a team",
      body: r.abstain
        ? `This could belong to more than one team, so it went to ` +
          `${t.team ?? "the first line"} — the first line — rather than ` +
          `being guessed at.`
        : `Routed to ${t.team ?? "the support team"}.`,
    },
    {
      title: "Checked against earlier cases",
      body: backed
        ? `Found ${backed} earlier ticket${backed === 1 ? "" : "s"} describing ` +
          `the same problem.`
        : "No earlier ticket describes quite this problem.",
    },
    {
      title:
        g.action === "auto"
          ? "Answered automatically"
          : g.action === "suggest"
          ? "Held for a person to confirm"
          : "Passed to a person",
      body:
        g.action === "auto"
          ? "This answer has worked before and the system can stand behind it."
          : g.action === "suggest"
          ? "There is a likely answer, but not one the system will send on its own. " +
            "Someone will check it first."
          : "Nothing on file matches closely enough, so a person will work on it.",
    },
  ];

  return (
    <ol className="mt-s4 border-t border-line">
      {steps.map((s, i) => (
        <li key={s.title} className="flex gap-s3 border-b border-line py-s3">
          <span className="mt-[2px] flex size-6 shrink-0 items-center justify-center rounded-pill bg-accent-soft text-xs font-bold text-accent-soft-ink">
            {i + 1}
          </span>
          <span>
            <span className="block text-md font-semibold text-ink">{s.title}</span>
            <span className="block text-md leading-[1.55] text-ink-2">{s.body}</span>
          </span>
        </li>
      ))}
    </ol>
  );
}

function Outcome({ d }) {
  const t = d.ticket ?? {};
  const auto = d.auto_resolved;
  const fix = d.triage?.gate?.resolution;

  return (
    <section
      className={`mt-s6 rounded-lg border p-s5 ${
        auto ? "border-good-line bg-good-bg" : "border-warn-line bg-warn-bg"
      }`}
    >
      <p className="font-mono text-md text-ink-2">Ticket {t.ref}</p>
      <h2 className="mt-s1 text-xl font-bold tracking-[-0.018em] text-ink">
        {auto
          ? "This one we could answer straight away"
          : `Your ticket is with the ${t.team ?? "support team"}`}
      </h2>

      {auto && fix ? (
        <>
          <div className="mt-s3 rounded border border-line bg-surface p-s4 text-base leading-[1.6] text-ink">
            {fix}
          </div>
          <p className="mt-s3 text-md leading-[1.55] text-ink-2">
            If that does not resolve it, contact the ICT desk quoting{" "}
            <b>{t.ref}</b> and the ticket will be reopened for a person to look
            at.
          </p>
        </>
      ) : (
        <p className="mt-s3 text-md leading-[1.55] text-ink-2">
          We have categorised it as <b>{t.category ?? "a support request"}</b> and
          sent it to <b>{t.team ?? "the support team"}</b>. You will be contacted
          there.
        </p>
      )}

      <details className="mt-s4 rounded border border-line bg-surface">
        <summary className="cursor-pointer px-s4 py-s3 text-md font-semibold text-ink">
          What happened to it, step by step
        </summary>
        <div className="px-s4 pb-s4">
          <Journey d={d} />
        </div>
      </details>

      <p className="mt-s4 flex items-center gap-s2 text-md">
        <Icon name="arrow" className="text-accent-soft-ink" />
        <Link
          to={`${PATHS.track}?ref=${encodeURIComponent(t.ref ?? "")}`}
          className="font-semibold text-accent-soft-ink hover:underline"
        >
          Follow this ticket
        </Link>
      </p>
    </section>
  );
}
