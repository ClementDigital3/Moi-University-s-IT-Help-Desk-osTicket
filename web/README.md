# web — the SmartDesk front end

The requester-facing half of the help desk, as a single React application: the
landing page that explains the system, the form that opens a ticket, and the
page that shows what happened to it.

It is a separate application from the rest of the project. Everything else here
is Python serving hand-written HTML; this is React, built by Vite. It holds no
model code — it talks to the running system over its HTTP API.

## Running it

```
cd web
npm install        # first time only
npm run dev        # http://localhost:5173
```

**Two servers are needed.** This app is on `:5173`; the ticketing system is the
Python server on `:8000`, started from the project root with `make serve`.
Vite proxies `/api` to it (see `vite.config.js`), so from the browser's point of
view everything is same-origin: no CORS, and no change to `serve.py`. Without
the Python server the pages still render, but submitting and tracking fail with
"Could not reach the help desk".

```
npm run build      # → dist/
npm run preview    # serve the build on :4173, same /api proxy
```

The split exists because `serve.py` hands out named files and nothing else — it
cannot serve a built bundle without a change, and the backend was out of scope.
If running two servers becomes tiresome, teaching `serve.py` to serve `web/dist`
is a small change.

## The pages

| Route | What it does | API |
|---|---|---|
| `/` | The landing page. Static; the hero queue is sample data. | — |
| `/submit` | Opens a ticket, then shows the outcome: either the answer the gate was willing to stand behind, or the team it went to. | `POST /api/intake`, `GET /api/ready` |
| `/track` | One ticket by reference, with its history. Deep-linkable as `/track?ref=MU-0011`. | `GET /api/tickets?ref=…` |

`/track` filters the event trail through an allowlist (`PUBLIC` in
[Track.jsx](src/pages/Track.jsx)) so internal events — confidence scores, team
reassignments, what the model suggested — never reach the requester. The staff
pages at `:8000/helpdesk` show the same ticket unfiltered. **Add a new event
kind to the backend and it stays invisible here until someone adds it to that
list, which is the safe default.**

## Where things are

| Path | What |
|---|---|
| `src/config/routes.js` | Every link. `PATHS` for in-app routes, `EXTERNAL` for the pages on the Python server, `TODO` for the ones that do not exist yet. Set `VITE_APP_ORIGIN` to move the external ones off localhost. |
| `src/config/stats.js` | The four figures in the dark strip — **all placeholders, each with a TODO** |
| `src/lib/api.js` | Every call to the backend. Nothing throws; failures come back as `{ error }` and the pages render them. |
| `src/lib/theme.js` | Light/dark, sharing `localStorage["ui-theme"]` with the HTML pages, so the choice carries across both apps. |
| `src/styles/tokens.css` | Imports `shared/ui.css` and adds the four band tokens the landing page needs. |
| `src/data/tickets.js` | The sample queue in the hero mockup. Static by design, not live data. |
| `src/components/` | Button, FeatureCard, Step, AudienceCard, TicketRow, PriorityChip, Logo, Icon |
| `src/sections/` | One file per band of the landing page, composed in `src/pages/Landing.jsx` |
| `tailwind.config.js` | Every colour is a `var()` pointing at a `ui.css` token |

## Two things to know before changing it

**One design system, through CSS variables.** `tailwind.config.js` defines no
hex values: `bg-surface` resolves to `var(--surface)`, which `shared/ui.css`
sets. That stylesheet is the project's single source of truth, so this app and
the Python server's pages stay in step, and **dark mode works with no `dark:`
variants anywhere** — the tokens change, every class follows. The consequence is
that editing a colour here means editing `shared/ui.css`, which changes the
other eight pages too. That is the point, but it is worth knowing before you do
it.

**The stats are invented.** The Figma frame they came from is titled "Stats
(placeholder figures)" and the numbers were never measured.
`src/config/stats.js` says so against each one, with where the real figure could
come from. Three of the four are measurable from work already done; the "3×
faster first response" is not, and should be measured or dropped rather than
published.

## Versions

Pinned to Vite 5 and Tailwind 3.4 because this machine runs Node 18, which is
below the floor for Vite 7 and Tailwind 4. If Node is upgraded to 20 LTS, both
can move up; until then, do not let `npm install` drift onto a newer major.

There is no webfont. Type comes from `--font` in `shared/ui.css`, a system
stack. The project is built to run offline — a USB distribution, a Windows
runtime, a server whose docstring promises it works with the wifi off — and a
font CDN would be the one thing on the page that needs the internet.
