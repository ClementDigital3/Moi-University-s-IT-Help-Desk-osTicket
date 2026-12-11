import Icon from "./Icon.jsx";

/** The pill above the hero headline. */
export default function Badge({ children }) {
  return (
    <span className="inline-flex items-center gap-s2 rounded-pill bg-good-bg py-s1 pl-s3 pr-s3 text-md font-semibold text-good-ink">
      <Icon name="sparkle" />
      {children}
    </span>
  );
}
