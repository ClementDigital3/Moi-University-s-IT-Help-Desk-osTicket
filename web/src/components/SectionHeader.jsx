/** Eyebrow, heading, and an optional line under it. */
export default function SectionHeader({ eyebrow, title, body, id }) {
  return (
    <header className="flex flex-col items-center gap-s3 text-center">
      <p className="text-sm font-bold tracking-[1.3px] text-accent-soft-ink">
        {eyebrow}
      </p>
      <h2
        id={id}
        className="max-w-[760px] text-display-sm font-bold tracking-[-0.8px] text-ink"
      >
        {title}
      </h2>
      {body && (
        <p className="max-w-[640px] text-lg leading-[1.6] text-ink-2">{body}</p>
      )}
    </header>
  );
}
