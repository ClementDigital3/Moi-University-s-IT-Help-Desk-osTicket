import { STATS, STATS_NOTE } from "../config/stats.js";
import { EXTERNAL } from "../config/routes.js";

/**
 * The dark strip.
 *
 * The design called this "Stats (placeholder figures)". The figures are no
 * longer placeholders -- see config/stats.js, where each one names the table
 * it came from -- so the strip now also says where they were measured and
 * links to the tables. A number on a landing page that a reader cannot go and
 * check is a claim, not a result.
 */
export default function Stats() {
  return (
    <section className="w-full bg-band">
      <div className="band flex flex-col gap-s5 py-s7">
        <div className="grid grid-cols-2 gap-s5 lg:grid-cols-4">
          {STATS.map((s) => (
            <div key={s.label} className="flex flex-col items-center gap-s1 text-center">
              <p className="text-display-sm font-extrabold tracking-[-0.88px] text-band-ink">
                {s.value}
              </p>
              <p className="text-base font-medium text-band-ink-2">{s.label}</p>
            </div>
          ))}
        </div>

        <p className="text-center text-sm text-band-ink-2">
          {STATS_NOTE}{" "}
          <a
            href={EXTERNAL.findings}
            className="underline underline-offset-2 transition-colors hover:text-band-ink"
          >
            See the full tables
          </a>
          .
        </p>
      </div>
    </section>
  );
}
