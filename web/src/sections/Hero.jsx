import Badge from "../components/Badge.jsx";
import Button from "../components/Button.jsx";
import KpiTile from "../components/KpiTile.jsx";
import TicketRow from "../components/TicketRow.jsx";
import Icon from "../components/Icon.jsx";
import { PATHS } from "../config/routes.js";
import { SAMPLE_TICKETS, SAMPLE_KPIS } from "../data/tickets.js";

const TRUST = ["Auto-categorised in seconds", "Priority by context", "SLA tracked"];

/**
 * The hero (Figma 2:31): copy on the left, a mockup of the product on the
 * right.
 *
 * The design hangs a navy "AI triage" card off the mockup's lower-left corner,
 * quoting a ticket number, a route and a 94% confidence. It is gone on
 * purpose. Those were invented numbers presented in the shape of a live
 * reading, on the one page a visitor meets before they trust anything else
 * here, and the measured figures this system does have live in the findings.
 * Do not reinstate it without real numbers behind it.
 */
export default function Hero() {
  return (
    <section className="w-full bg-plane">
      {/*
        The design's two columns are 560 and 600 wide, side by side in a
        1200px row -- which only exists at 1440 and above. Written as fixed
        widths they overflow every narrower desktop, so they are written as
        the ratio instead: 560:600 at full width, the same proportion all the
        way down to where the hero stacks.
      */}
      <div className="band grid grid-cols-1 gap-s6 pb-s7 pt-s6 xl:grid-cols-[560fr_600fr] xl:items-center xl:pb-[104px] xl:pt-[88px]">
        <div className="flex w-full min-w-0 flex-col items-start gap-s5">
          <Badge>Context-aware machine learning for ICT support</Badge>

          <h1 className="text-display font-extrabold tracking-[-1.68px] text-ink">
            Every ICT issue, routed to the right team — automatically.
          </h1>

          <p className="text-lg leading-[1.6] text-ink-2">
            SmartDesk reads each ticket, understands who raised it, where and when,
            then predicts its category and priority and sends it straight to the
            team that can fix it.
          </p>

          <div className="flex flex-col gap-s3 self-stretch sm:flex-row sm:self-auto">
            <Button variant="primary" to={PATHS.submit} showArrow>
              Submit a ticket
            </Button>
            <Button variant="secondary" to={PATHS.track}>
              Track my ticket
            </Button>
          </div>

          <ul className="flex flex-col gap-s3 sm:flex-row sm:flex-wrap sm:gap-s5">
            {TRUST.map((t) => (
              <li key={t} className="flex items-center gap-s2">
                <Icon name="check-small" className="text-good" />
                <span className="text-md font-medium text-ink-2">{t}</span>
              </li>
            ))}
          </ul>
        </div>

        {/* Product preview */}
        <div className="w-full min-w-0">
          <div className="overflow-hidden rounded-lg border border-line bg-surface shadow-lift">
            <div className="flex items-center gap-s2 border-b border-line bg-surface-2 px-s4 py-s3">
              <Icon name="window-dot-1" />
              <Icon name="window-dot-2" />
              <Icon name="window-dot-3" />
              <p className="ml-s1 text-md font-medium text-ink-3">
                Ticket queue · Today
              </p>
            </div>

            <div className="flex flex-col gap-s3 px-s4 pb-s5 pt-s4">
              <div className="flex gap-s3">
                {SAMPLE_KPIS.map((k) => (
                  <KpiTile key={k.label} value={k.value} label={k.label} />
                ))}
              </div>

              <p className="text-xs font-bold tracking-[0.88px] text-ink-3">
                INCOMING
              </p>

              {SAMPLE_TICKETS.map((t) => (
                <TicketRow key={t.meta} {...t} />
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
