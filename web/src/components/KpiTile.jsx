/** One of the three figures above the sample queue in the hero mockup. */
export default function KpiTile({ value, label }) {
  return (
    <div className="min-w-0 flex-1 rounded-sm bg-surface-2 px-s3 py-s3">
      <p className="whitespace-nowrap text-xl font-bold tracking-[-0.22px] text-ink">
        {value}
      </p>
      <p className="text-sm font-medium leading-tight text-ink-3">{label}</p>
    </div>
  );
}
