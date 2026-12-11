import Button from "../components/Button.jsx";
import { PATHS, EXTERNAL } from "../config/routes.js";

/** The closing call to action: an accent box inset in a plain band. */
export default function CallToAction() {
  return (
    <section className="w-full bg-plane">
      <div className="band py-s7 xl:py-[112px]">
        <div className="flex flex-col items-center gap-s4 rounded-lg bg-accent px-s5 py-s7 text-center sm:px-s7">
          <h2 className="max-w-[960px] text-display-sm font-extrabold tracking-[-0.88px] text-accent-ink">
            Stop sorting tickets. Start solving them.
          </h2>
          <p className="max-w-[620px] text-lg leading-[1.6] text-accent-ink">
            Bring every ICT request into one smart queue — categorised, prioritised
            and routed before anyone touches it.
          </p>
          <div className="flex flex-col items-center gap-s3 pt-s2 sm:flex-row">
            <Button variant="inverse" to={PATHS.submit} showArrow>
              Submit a ticket
            </Button>
            <a
              href={EXTERNAL.support}
              className="px-s4 text-base font-semibold text-accent-ink underline-offset-4 hover:underline"
            >
              Talk to ICT support
            </a>
          </div>
        </div>
      </div>
    </section>
  );
}
