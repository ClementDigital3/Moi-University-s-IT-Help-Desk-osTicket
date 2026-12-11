import PriorityChip from "./PriorityChip.jsx";

/**
 * One row of the sample queue in the hero mockup.
 *
 * On a narrow screen the category and priority drop below the text rather
 * than squeezing it: the title is the part worth reading, and three columns
 * do not fit on a phone.
 */
export default function TicketRow({ title, meta, category, priority }) {
  return (
    <div className="flex flex-col gap-s2 rounded-sm border border-line bg-surface px-s4 py-s3 sm:flex-row sm:items-center sm:gap-s3">
      <div className="min-w-0 flex-1">
        <p className="truncate text-md font-semibold text-ink">{title}</p>
        <p className="truncate text-sm text-ink-3">{meta}</p>
      </div>
      <div className="flex shrink-0 items-center gap-s2">
        <span className="rounded-pill bg-surface-2 px-s2 py-[3px] text-sm font-medium text-ink-2">
          {category}
        </span>
        <PriorityChip level={priority} />
      </div>
    </div>
  );
}
