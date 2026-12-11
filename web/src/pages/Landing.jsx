import Hero from "../sections/Hero.jsx";
import Stats from "../sections/Stats.jsx";
import Features from "../sections/Features.jsx";
import HowItWorks from "../sections/HowItWorks.jsx";
import Audiences from "../sections/Audiences.jsx";
import CallToAction from "../sections/CallToAction.jsx";

/** The landing page, in the order the design lays it out. */
export default function Landing() {
  return (
    <>
      <Hero />
      <Stats />
      <Features />
      <HowItWorks />
      <Audiences />
      <CallToAction />
    </>
  );
}
