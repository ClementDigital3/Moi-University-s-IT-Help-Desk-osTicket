import Icon from "./Icon.jsx";

/** One of the six feature cards. */
export default function FeatureCard({ icon, title, children }) {
  return (
    <article className="flex flex-col gap-s4 rounded-lg border border-line bg-surface p-s5 shadow-card">
      <span className="flex size-12 shrink-0 items-center justify-center rounded bg-accent-soft text-accent-soft-ink">
        <Icon name={icon} />
      </span>
      <h3 className="text-xl font-semibold leading-[1.3] text-ink">{title}</h3>
      <p className="text-base leading-[1.55] text-ink-2">{children}</p>
    </article>
  );
}
