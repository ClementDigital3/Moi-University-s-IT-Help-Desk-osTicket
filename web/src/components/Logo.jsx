import { Link } from "react-router-dom";
import Icon from "./Icon.jsx";

/**
 * The mark and wordmark. The `onBand` variant is for the dark strips, where
 * the ink tokens would be the wrong way round.
 */
export default function Logo({ onBand = false }) {
  return (
    <Link to="/" className="flex items-center gap-s2" aria-label="SmartDesk home">
      <span className="flex size-9 shrink-0 items-center justify-center rounded-sm bg-accent text-accent-ink">
        <Icon name="headset" />
      </span>
      <span className="flex flex-col leading-none">
        <span
          className={`text-lg font-bold tracking-[-0.18px] ${
            onBand ? "text-band-ink" : "text-ink"
          }`}
        >
          SmartDesk
        </span>
        <span
          className={`mt-[3px] text-xs font-semibold tracking-[0.8px] ${
            onBand ? "text-band-ink-2" : "text-ink-3"
          }`}
        >
          ICT HELP DESK
        </span>
      </span>
    </Link>
  );
}
