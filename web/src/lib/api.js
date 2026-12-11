/**
 * The ticketing system's HTTP interface, as this app uses it.
 *
 * Paths are relative because Vite proxies /api to the Python server (see
 * vite.config.js): same-origin from the browser's point of view, no CORS, and
 * no change to serve.py. If the two are ever served together these calls are
 * already correct.
 *
 * Every function resolves to either the parsed body or an object with an
 * `error` string. The callers render that error rather than throwing, because
 * a requester who has just typed out their problem should be told the server
 * is unreachable, not shown a blank screen.
 */
async function request(path, options) {
  let res;
  try {
    res = await fetch(path, options);
  } catch (e) {
    return { error: "Could not reach the help desk. Is the service running?" };
  }
  let body;
  try {
    body = await res.json();
  } catch {
    return { error: `The server answered with ${res.status}.` };
  }
  return body;
}

const postJSON = (path, payload) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

/** Open a ticket. It is categorised, routed and gated on the way in. */
export const submitTicket = ({ subject, description, requester }) =>
  postJSON("/api/intake", { subject, description, requester });

/** One ticket and everything that has happened to it. */
export const getTicket = (ref) =>
  request(`/api/tickets?ref=${encodeURIComponent(ref)}`);

/** Whether the models have finished warming up. */
export const getReady = () => request("/api/ready");

/** The canned example tickets the demo pages share. */
export const getExamples = () => request("/api/examples");
