import { Link } from "react-router-dom";
import Icon from "./Icon.jsx";

/**
 * The design's four button types, on the project's tokens.
 *
 * One arrow asset serves all four now: it inherits the button's text colour,
 * so it is correct on an accent fill, on a surface, and in dark mode, without
 * four copies of the same shape in four colours.
 *
 * Renders a router Link for an in-app path, an <a> for anything leaving the
 * app, and a <button> when given onClick -- the component should not be the
 * thing that decides a call to action must be a link.
 */
const VARIANTS = {
  primary: "bg-accent text-accent-ink hover:brightness-110",
  secondary: "bg-surface text-ink border border-line hover:bg-surface-2",
  ghost: "bg-transparent text-ink hover:bg-surface-2",
  inverse: "bg-surface text-accent-soft-ink hover:bg-accent-soft",
};

export default function Button({
  children,
  variant = "primary",
  showArrow = false,
  to,
  href,
  className = "",
  disabled = false,
  ...rest
}) {
  const classes = [
    "inline-flex items-center justify-center gap-s2 rounded-sm",
    "px-s5 py-s3 text-base font-semibold leading-none",
    "transition-[background,filter] duration-150",
    disabled ? "cursor-not-allowed opacity-60" : "",
    VARIANTS[variant] ?? VARIANTS.primary,
    className,
  ].join(" ");

  const inner = (
    <>
      <span>{children}</span>
      {showArrow && <Icon name="arrow" />}
    </>
  );

  if (to && !disabled)
    return (
      <Link to={to} className={classes} {...rest}>
        {inner}
      </Link>
    );
  if (href && !disabled)
    return (
      <a href={href} className={classes} {...rest}>
        {inner}
      </a>
    );
  return (
    <button type="button" className={classes} disabled={disabled} {...rest}>
      {inner}
    </button>
  );
}
