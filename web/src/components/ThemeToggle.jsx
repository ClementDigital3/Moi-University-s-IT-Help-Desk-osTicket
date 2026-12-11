import { useState } from "react";
import { currentTheme, setTheme } from "../lib/theme.js";

/**
 * Light and dark. Writes the same localStorage key as the rest of the system,
 * so the choice carries across to the pages this app links to.
 */
export default function ThemeToggle({ className = "" }) {
  const [theme, set] = useState(currentTheme);
  const next = theme === "dark" ? "light" : "dark";
  return (
    <button
      type="button"
      onClick={() => set(setTheme(next))}
      className={`rounded-sm border border-line bg-surface px-s3 py-s2 text-sm font-semibold text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink ${className}`}
      aria-label={`Switch to ${next} theme`}
    >
      {next === "dark" ? "Dark" : "Light"}
    </button>
  );
}
