/**
 * Where every link goes.
 *
 * Two kinds. The requester's journey -- open a ticket, check on it -- is built
 * in this app, so those are router paths. The staff pages and the research
 * views are rendered by the Python server.
 *
 * In production both are the SAME origin: the Python server serves this app's
 * build at "/", so the staff links are plain absolute paths and no origin is
 * written anywhere. In development this app runs on Vite's port instead, and
 * those paths would 404, so .env.development points them back at :8000. That
 * is the only difference between the two, and it is one variable.
 *
 * The rest of the design's links describe pages that do not exist. They are
 * marked PLACEHOLDER and go nowhere on purpose: a link that quietly points at
 * the wrong page is worse than one that visibly points at nothing.
 */
export const APP_ORIGIN = import.meta.env.VITE_APP_ORIGIN ?? "";

/** In this app. */
export const PATHS = {
  home: "/",
  submit: "/submit",
  track: "/track",
};

/** Rendered by the Python server -- same origin in production. */
export const EXTERNAL = {
  /* Where a requester goes to reach ICT: the support centre, which is written
     for them -- how to describe a problem, and how to check one they already
     raised. NOT /helpdesk. That is the staff control panel: a student who
     clicks "Talk to ICT support" and lands in the queue has been shown
     somebody else's tool and no way to do the one thing they came to do. */
  support: `${APP_ORIGIN}/portal`,
  /* The support centre's third tab: how to write a ticket that reaches the
     right team first time. A real page, so it is linked rather than left
     as a placeholder. */
  helpCentre: `${APP_ORIGIN}/portal#help`,
  /* Staff only, and the label has to say so for the same reason. */
  signIn: `${APP_ORIGIN}/helpdesk`,
  helpdesk: `${APP_ORIGIN}/helpdesk`,
  console: `${APP_ORIGIN}/console`,
  findings: `${APP_ORIGIN}/dashboard`,
};

/**
 * Sections of the landing page.
 *
 * Absolute, not bare "#features": these links sit in the nav on every page, and
 * a bare fragment resolves against whatever path you are on, so from /submit it
 * pointed at a section that is not rendered there and did nothing. With the
 * leading slash the browser goes home first and then scrolls -- and on the
 * landing page itself the path already matches, so it is still a plain
 * same-document jump with no reload.
 */
export const ANCHORS = {
  features: "/#features",
  howItWorks: "/#how-it-works",
  forTeams: "/#who-its-for",
};

/** PLACEHOLDER: no such page exists yet. */
export const TODO = "#";
