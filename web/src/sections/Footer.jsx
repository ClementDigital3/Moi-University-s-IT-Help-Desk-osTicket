import { Link } from "react-router-dom";
import Logo from "../components/Logo.jsx";
import { PATHS, EXTERNAL, TODO } from "../config/routes.js";

const COLUMNS = [
  {
    heading: "Product",
    links: [
      { label: "Submit a ticket", to: PATHS.submit },
      { label: "Track a ticket", to: PATHS.track },
      { label: "Knowledge base", href: TODO },
    ],
  },
  {
    heading: "Support",
    links: [
      { label: "Help centre", href: EXTERNAL.helpCentre },
      { label: "Service status", href: TODO },
      { label: "Contact ICT", href: EXTERNAL.support },
    ],
  },
  {
    heading: "Research",
    links: [
      { label: "The live console", href: EXTERNAL.console },
      { label: "Findings", href: EXTERNAL.findings },
      { label: "Methodology", href: TODO },
    ],
  },
];

const linkClass =
  "text-md text-band-ink-2 transition-colors hover:text-band-ink";

export default function Footer() {
  return (
    <footer className="w-full bg-band">
      <div className="band flex flex-col gap-s6 pb-s6 pt-s7">
        <div className="flex flex-col justify-between gap-s6 lg:flex-row lg:items-start">
          <div className="flex flex-col gap-s4">
            <Logo onBand />
            <p className="max-w-[320px] text-md leading-[1.6] text-band-ink-2">
              A context-aware machine learning help desk for faster, fairer ICT
              support.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-s6 sm:grid-cols-3 lg:gap-s7">
            {COLUMNS.map((col) => (
              <div key={col.heading} className="flex flex-col gap-s3">
                <p className="text-md font-bold text-band-ink">{col.heading}</p>
                {col.links.map((l) =>
                  l.to ? (
                    <Link key={l.label} to={l.to} className={linkClass}>
                      {l.label}
                    </Link>
                  ) : (
                    <a key={l.label} href={l.href} className={linkClass}>
                      {l.label}
                    </a>
                  )
                )}
              </div>
            ))}
          </div>
        </div>

        <hr className="h-px border-0 bg-band-2" />

        <div className="flex flex-col gap-s3 text-sm text-band-ink-2 sm:flex-row sm:items-start sm:justify-between">
          <p>
            © 2026 SmartDesk. Developed as part of MSc IT research at Moi
            University.
          </p>
          <p className="flex gap-s2">
            <a href={TODO} className="hover:text-band-ink">Privacy</a>
            <span aria-hidden="true">·</span>
            <a href={TODO} className="hover:text-band-ink">Terms</a>
            <span aria-hidden="true">·</span>
            <a href={TODO} className="hover:text-band-ink">Accessibility</a>
          </p>
        </div>
      </div>
    </footer>
  );
}
