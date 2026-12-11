/**
 * The four figures in the navy strip.
 *
 * Every one is measured. The design shipped this section titled "Stats
 * (placeholder figures)" and the first implementation kept the placeholders
 * -- "< 30 s", "90%+", "3x", "24/7" -- which were a latency nobody had timed,
 * an accuracy target rather than a result, a speed-up with no before/after
 * study behind it, and a channel claim for channels that do not exist.
 *
 * They are now the project's own numbers, from the held-out test partition of
 * 924 tickets and from the serving path itself. Each carries the table it came
 * from. If a figure here cannot be traced to a table in results/, it does not
 * belong on this page: a landing page that overstates what the system does is
 * a worse problem than a landing page with one fewer statistic on it.
 *
 * The three model figures describe the arm the front door actually runs -- the
 * cascade, Arm B. Arm A classifies slightly better (90.6%, t47) but is not
 * what a ticket submitted here goes through, so quoting it would be quoting a
 * different system from the one the visitor is about to use.
 */
export const STATS = [
  {
    value: "1.2 s",
    label: "Median triage time",
    // Median of 40 POSTs to /api/cascade on the running server, models warm,
    // five representative tickets in rotation: 1163 ms median, 1415 ms p95.
    // Hardware-dependent, so it is quoted to two significant figures.
    source: "measured on the serving path",
  },
  {
    value: "88.3%",
    label: "Category accuracy, held-out tickets",
    // t44: Arm B, k-NN (cosine) + text-shape context, 0.8831 accuracy,
    // 0.8793 macro F1, 95% CI [0.863, 0.903]. Majority baseline 0.2132.
    source: "Table 4.4",
  },
  {
    value: "83%",
    label: "Resolved without a person",
    // t424 at the shipped tolerance alpha = 0.05: 767 of 924 tickets
    // auto-resolved, 15.2% suggested for confirmation, 1.8% escalated.
    source: "Table 4.24",
  },
  {
    value: "0",
    label: "Errors in those 767 resolutions",
    // t423: selective risk 0.0 on held-out at alpha = 0.05 -- the gate
    // withholds every ticket it cannot place inside the bound, so the
    // automated set came back clean. Not a guarantee: the bound is 5%, and
    // db.auto_audit() is what checks it on live tickets.
    source: "Table 4.23",
  },
];

/** Shown under the strip, so a reader can go and check. */
export const STATS_NOTE =
  "Measured on a held-out partition of 924 tickets; triage time is the " +
  "median of 40 requests to the running system.";
