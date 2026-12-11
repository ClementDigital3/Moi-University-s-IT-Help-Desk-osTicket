import arrow from "../assets/icons/arrow.svg?raw";
import book from "../assets/icons/book.svg?raw";
import branch from "../assets/icons/branch.svg?raw";
import check from "../assets/icons/check.svg?raw";
import checkSmall from "../assets/icons/check-small.svg?raw";
import clock from "../assets/icons/clock.svg?raw";
import dotAmber from "../assets/icons/dot-amber.svg?raw";
import dotGreen from "../assets/icons/dot-green.svg?raw";
import dotRed from "../assets/icons/dot-red.svg?raw";
import headset from "../assets/icons/headset.svg?raw";
import pin from "../assets/icons/pin.svg?raw";
import sparkle from "../assets/icons/sparkle.svg?raw";
import tag from "../assets/icons/tag.svg?raw";
import triage from "../assets/icons/triage.svg?raw";
import windowDot1 from "../assets/icons/window-dot-1.svg?raw";
import windowDot2 from "../assets/icons/window-dot-2.svg?raw";
import windowDot3 from "../assets/icons/window-dot-3.svg?raw";
import zap from "../assets/icons/zap.svg?raw";

/**
 * The icon set, inlined rather than linked.
 *
 * These are the shapes exported from the design, with their colours rewritten
 * to currentColor so one file serves light and dark and whatever it sits on.
 * That only works if the SVG is in the document -- an <img> renders it in its
 * own context, where currentColor means nothing -- hence the inlining. The
 * markup is ours, checked into this repository, so there is nothing to
 * sanitise.
 *
 * Each file carries its own width and height from the design; the wrapper is
 * sized only when a particular placement needs a different one.
 */
const ICONS = {
  arrow,
  book,
  branch,
  check,
  "check-small": checkSmall,
  clock,
  "dot-amber": dotAmber,
  "dot-green": dotGreen,
  "dot-red": dotRed,
  headset,
  pin,
  sparkle,
  tag,
  triage,
  "window-dot-1": windowDot1,
  "window-dot-2": windowDot2,
  "window-dot-3": windowDot3,
  zap,
};

export default function Icon({ name, className = "" }) {
  const svg = ICONS[name];
  if (!svg) return null;
  return (
    <span
      aria-hidden="true"
      className={`inline-flex shrink-0 items-center justify-center [&>svg]:block ${className}`}
      dangerouslySetInnerHTML={{ __html: svg }}
    />
  );
}
