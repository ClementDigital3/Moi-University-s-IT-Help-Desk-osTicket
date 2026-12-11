import Button from "../components/Button.jsx";
import { PATHS } from "../config/routes.js";

export default function NotFound() {
  return (
    <div className="band py-s7">
      <div className="mx-auto max-w-read">
        <h1 className="text-3xl font-bold text-ink">No such page</h1>
        <p className="mt-s3 max-w-[62ch] text-lg text-ink-2">
          That address does not exist here. If you were trying to check on a
          ticket, you need its number.
        </p>
        <div className="mt-s5 flex flex-wrap gap-s3">
          <Button to={PATHS.home}>Back to the start</Button>
          <Button variant="secondary" to={PATHS.track}>
            Check a ticket
          </Button>
        </div>
      </div>
    </div>
  );
}
