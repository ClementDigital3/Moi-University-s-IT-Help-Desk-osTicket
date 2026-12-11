import SectionHeader from "../components/SectionHeader.jsx";
import FeatureCard from "../components/FeatureCard.jsx";

const FEATURES = [
  {
    icon: "tag",
    title: "Automatic categorisation",
    body: "Machine learning classifies every ticket — network, hardware, software, accounts — the moment it is submitted.",
  },
  {
    icon: "zap",
    title: "Context-aware priority",
    body: "Priority is predicted from who is affected, where they are, the time of day and the academic calendar — not keywords alone.",
  },
  {
    icon: "branch",
    title: "Smart routing",
    body: "Tickets go straight to the right support team or technician, cutting hand-offs and reassignments.",
  },
  {
    icon: "pin",
    title: "Campus-wide context",
    body: "Knows the campus, building and department behind each request, so on-site issues reach the nearest team.",
  },
  {
    icon: "clock",
    title: "SLA tracking & alerts",
    body: "Live response and resolution timers, with escalation before a deadline is missed.",
  },
  {
    icon: "book",
    title: "Self-service answers",
    body: "Suggests knowledge-base articles as users type, so common issues are solved without a ticket.",
  },
];

export default function Features() {
  return (
    <section id="features" className="w-full bg-surface-2">
      <div className="band flex flex-col items-center gap-s7 py-s7 xl:py-[112px]">
        <SectionHeader
          eyebrow="FEATURES"
          title="Built to take the sorting out of support"
          body="Your ICT team should spend its time fixing problems, not triaging them."
        />
        <div className="grid w-full grid-cols-1 gap-s5 md:grid-cols-2 xl:grid-cols-3">
          {FEATURES.map((f) => (
            <FeatureCard key={f.title} icon={f.icon} title={f.title}>
              {f.body}
            </FeatureCard>
          ))}
        </div>
      </div>
    </section>
  );
}
