import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import Logo from "../components/Logo.jsx";
import Button from "../components/Button.jsx";
import ThemeToggle from "../components/ThemeToggle.jsx";
import { PATHS, EXTERNAL, ANCHORS } from "../config/routes.js";

const LINKS = [
  { label: "Features", href: ANCHORS.features },
  { label: "How it works", href: ANCHORS.howItWorks },
  { label: "For teams", href: ANCHORS.forTeams },
];

/**
 * The top bar. The design draws one state, everything in a row; below the
 * width that fits in, the links go behind a disclosure and the actions stack.
 */
export default function Nav() {
  const [open, setOpen] = useState(false);
  // The logo goes home, but on a page that is not the landing page that is the
  // only way back and nothing says so. Name it.
  const away = useLocation().pathname !== PATHS.home;

  return (
    <header className="sticky top-0 z-50 w-full border-b border-line bg-surface">
      <div className="band flex items-center justify-between py-s3">
        <Logo />

        <nav className="hidden items-center gap-s6 lg:flex" aria-label="Sections">
          {away && (
            <Link
              to={PATHS.home}
              className="text-base font-medium text-ink-2 transition-colors hover:text-ink"
            >
              Home
            </Link>
          )}
          {LINKS.map((l) => (
            <a
              key={l.label}
              href={l.href}
              className="text-base font-medium text-ink-2 transition-colors hover:text-ink"
            >
              {l.label}
            </a>
          ))}
          <Link
            to={PATHS.track}
            className="text-base font-medium text-ink-2 transition-colors hover:text-ink"
          >
            Track a ticket
          </Link>
        </nav>

        <div className="hidden items-center gap-s2 md:flex">
          <ThemeToggle />
          <Button variant="ghost" href={EXTERNAL.signIn}>
            Staff sign in
          </Button>
          <Button variant="primary" to={PATHS.submit}>
            Submit a ticket
          </Button>
        </div>

        <button
          type="button"
          className="flex size-10 items-center justify-center rounded-sm border border-line text-ink lg:hidden"
          aria-expanded={open}
          aria-controls="mobile-menu"
          aria-label={open ? "Close menu" : "Open menu"}
          onClick={() => setOpen((v) => !v)}
        >
          <span aria-hidden="true" className="text-lg leading-none">
            {open ? "✕" : "☰"}
          </span>
        </button>
      </div>

      {open && (
        <div id="mobile-menu" className="band flex flex-col gap-s1 pb-s4 lg:hidden">
          {away && (
            <Link
              to={PATHS.home}
              onClick={() => setOpen(false)}
              className="rounded-sm px-s2 py-s3 text-base font-medium text-ink-2 hover:bg-surface-2 hover:text-ink"
            >
              Home
            </Link>
          )}
          {LINKS.map((l) => (
            <a
              key={l.label}
              href={l.href}
              onClick={() => setOpen(false)}
              className="rounded-sm px-s2 py-s3 text-base font-medium text-ink-2 hover:bg-surface-2 hover:text-ink"
            >
              {l.label}
            </a>
          ))}
          <Link
            to={PATHS.track}
            onClick={() => setOpen(false)}
            className="rounded-sm px-s2 py-s3 text-base font-medium text-ink-2 hover:bg-surface-2 hover:text-ink"
          >
            Track a ticket
          </Link>
          <div className="mt-s2 flex flex-col gap-s2 md:hidden">
            <Button variant="secondary" href={EXTERNAL.signIn}>
              Staff sign in
            </Button>
            <Button variant="primary" to={PATHS.submit}>
              Submit a ticket
            </Button>
            <ThemeToggle className="self-start" />
          </div>
        </div>
      )}
    </header>
  );
}
