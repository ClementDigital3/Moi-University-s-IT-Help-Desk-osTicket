import SectionHeader from "../components/SectionHeader.jsx";
import AudienceCard from "../components/AudienceCard.jsx";

const AUDIENCES = [
  {
    eyebrow: "FOR USERS",
    title: "Students & staff",
    points: [
      "Report an issue in under a minute",
      "Track progress in real time",
      "Get instant self-help answers",
    ],
  },
  {
    eyebrow: "FOR TECHNICIANS",
    title: "ICT support teams",
    points: [
      "A pre-sorted, prioritised queue",
      "Full context on every request",
      "Fewer misrouted tickets",
    ],
  },
  {
    eyebrow: "FOR MANAGEMENT",
    title: "ICT leadership",
    points: [
      "Live SLA and workload dashboards",
      "Trends by campus and category",
      "Evidence for planning and budgets",
    ],
  },
];

/** Figma 2:233. */
export default function Audiences() {
  return (
    <section id="who-its-for" className="w-full bg-surface-2">
      <div className="band flex flex-col items-center gap-s7 py-s7 xl:py-[112px]">
        <SectionHeader eyebrow="WHO IT'S FOR" title="One system for everyone on campus" />
        <div className="grid w-full grid-cols-1 gap-s5 md:grid-cols-2 xl:grid-cols-3">
          {AUDIENCES.map((a) => (
            <AudienceCard key={a.title} {...a} />
          ))}
        </div>
      </div>
    </section>
  );
}
