/**
 * The queue shown inside the hero's dashboard mockup.
 *
 * Static sample data, as specified: this is a picture of the product, not a
 * live view of it. The four rows are the ones drawn in the design, kept word
 * for word so the page matches what was approved. Nothing here reaches the
 * ticketing server -- if it ever should, it belongs behind /api/tickets and
 * not in a marketing page.
 */
export const SAMPLE_TICKETS = [
  {
    title: "Wi-Fi down in Margaret Thatcher Library",
    meta: "#TKT-2041 · Student · Main Campus · 2m ago",
    category: "Network",
    priority: "high",
  },
  {
    title: "Cannot log in to student portal",
    meta: "#TKT-2040 · Student · Online · 6m ago",
    category: "Accounts",
    priority: "medium",
  },
  {
    title: "Projector not detected in LT 4",
    meta: "#TKT-2039 · Lecturer · School of IT · 11m ago",
    category: "Hardware",
    priority: "high",
  },
  {
    title: "Request: install SPSS on lab PCs",
    meta: "#TKT-2038 · Staff · Computer Lab 2 · 24m ago",
    category: "Software",
    priority: "low",
  },
];

/** The three figures above the queue in the mockup. Sample data too. */
export const SAMPLE_KPIS = [
  { value: "46", label: "Open tickets" },
  { value: "89%", label: "Auto-routed" },
  { value: "12 min", label: "Avg. first response" },
];
