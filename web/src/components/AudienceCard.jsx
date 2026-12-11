import Icon from "./Icon.jsx";

/** One of the three audience cards. */
export default function AudienceCard({ eyebrow, title, points }) {
  return (
    <article className="flex flex-col gap-s3 rounded-lg border border-line bg-surface p-s6">
      <p className="text-sm font-bold tracking-[0.96px] text-good-ink">{eyebrow}</p>
      <h3 className="text-2xl font-bold text-ink">{title}</h3>
      <ul className="flex flex-col gap-s3 pt-s2">
        {points.map((point) => (
          <li key={point} className="flex items-center gap-s2">
            <Icon name="check" className="text-good" />
            <span className="text-base font-medium text-ink-2">{point}</span>
          </li>
        ))}
      </ul>
    </article>
  );
}
