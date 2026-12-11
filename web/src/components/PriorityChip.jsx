import Icon from "./Icon.jsx";

/**
 * Priority, as a dot and a word.
 *
 * The word is there on purpose. Colour alone would make priority invisible to
 * anyone who cannot separate the red from the green, and this is the field a
 * technician scans a queue by -- which is also why the project's tokens pair
 * every status colour with ink and a background rather than one hue.
 */
const LEVELS = {
  high: { box: "bg-bad-bg text-bad-ink", dot: "dot-red", label: "High" },
  medium: { box: "bg-warn-bg text-warn-ink", dot: "dot-amber", label: "Medium" },
  low: { box: "bg-good-bg text-good-ink", dot: "dot-green", label: "Low" },
};

export default function PriorityChip({ level = "high" }) {
  const l = LEVELS[level] ?? LEVELS.high;
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-s1 rounded-pill px-s2 py-[3px] text-sm font-semibold ${l.box}`}
    >
      <Icon name={l.dot} />
      {l.label}
    </span>
  );
}
