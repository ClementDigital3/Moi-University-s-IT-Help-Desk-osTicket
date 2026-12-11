import SectionHeader from "../components/SectionHeader.jsx";
import Step from "../components/Step.jsx";

const STEPS = [
  {
    number: "01",
    title: "Submit",
    body: "Staff or students raise an issue on the web portal, by email or from their phone.",
  },
  {
    number: "02",
    title: "Understand",
    body: "The model reads the text and its context, then predicts category, priority and the right team.",
  },
  {
    number: "03",
    title: "Route",
    body: "The ticket lands in the right queue with an SLA clock and suggested fixes attached.",
  },
  {
    number: "04",
    title: "Resolve & learn",
    body: "Technicians close the ticket, and every outcome feeds back to sharpen the next prediction.",
  },
];

/** Figma 2:208. */
export default function HowItWorks() {
  return (
    <section id="how-it-works" className="w-full bg-plane">
      <div className="band flex flex-col items-center gap-s7 py-s7 xl:py-[112px]">
        <SectionHeader
          eyebrow="HOW IT WORKS"
          title="From report to resolution in four steps"
        />
        <ol className="grid w-full grid-cols-1 gap-s6 sm:grid-cols-2 xl:grid-cols-4">
          {STEPS.map((s) => (
            <Step key={s.number} number={s.number} title={s.title}>
              {s.body}
            </Step>
          ))}
        </ol>
      </div>
    </section>
  );
}
