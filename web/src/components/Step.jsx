/** One of the four numbered steps. */
export default function Step({ number, title, children }) {
  return (
    <li className="flex flex-col items-start gap-s3">
      <span className="flex size-12 shrink-0 items-center justify-center rounded-pill bg-accent text-base font-bold text-accent-ink">
        {number}
      </span>
      <h3 className="text-lg font-semibold text-ink">{title}</h3>
      <p className="text-base leading-[1.55] text-ink-2">{children}</p>
    </li>
  );
}
