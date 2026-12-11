/**
 * A ticket's state, in the words the database uses.
 *
 * The four statuses the system actually records. "duplicate" gets the muted
 * treatment rather than a status colour: it is not good or bad news, it is
 * bookkeeping.
 */
const STATES = {
  open: "bg-warn-bg text-warn-ink border-warn-line",
  resolved: "bg-good-bg text-good-ink border-good-line",
  referred: "bg-accent-soft text-accent-soft-ink border-transparent",
  duplicate: "bg-surface-2 text-ink-3 border-line",
};

export default function StatusPill({ status }) {
  const cls = STATES[status] ?? STATES.duplicate;
  return (
    <span
      className={`inline-block rounded-pill border px-s2 py-[3px] text-xs font-bold uppercase tracking-[.04em] ${cls}`}
    >
      {status}
    </span>
  );
}
