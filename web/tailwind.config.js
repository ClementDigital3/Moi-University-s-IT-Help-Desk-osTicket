/**
 * Tailwind, bound to the project's design tokens.
 *
 * Every colour here is a var(), not a hex. That is the whole trick: the values
 * live in shared/ui.css, which ships light and dark versions of each token and
 * switches them with :root[data-theme]. Because the utilities resolve through
 * the variable, dark mode needs no `dark:` variants anywhere in this app --
 * `bg-surface` is white in light and #1b1d25 in dark, and no component has to
 * know which. The same mechanism the hand-written pages use, so the two agree.
 *
 * The scales are the project's too, which is why they look unusual: the type
 * steps are 11 / 12.5 / 13.5 / 15 / 17 / 20 / 26 / 32, not Tailwind's, and the
 * spacing steps are 4 / 8 / 12 / 16 / 22 / 30 / 44 -- multiples of four, but
 * not a linear ramp. Tailwind's own numeric spacing stays available alongside.
 */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  darkMode: ["selector", '[data-theme="dark"]'],
  theme: {
    // Replaces Tailwind's scale outright: there is one type scale in this
    // project and a component reaching for text-[13px] is a bug.
    fontSize: {
      xs: ["var(--t-xs)", { lineHeight: "1.45" }],
      sm: ["var(--t-sm)", { lineHeight: "1.45" }],
      md: ["var(--t-md)", { lineHeight: "1.5" }],
      base: ["var(--t-base)", { lineHeight: "1.5" }],
      lg: ["var(--t-lg)", { lineHeight: "1.5" }],
      xl: ["var(--t-xl)", { lineHeight: "1.35" }],
      "2xl": ["var(--t-2xl)", { lineHeight: "1.25" }],
      "3xl": ["var(--t-3xl)", { lineHeight: "1.18" }],
      // Above the app's scale, for the landing page's display type only.
      display: ["clamp(2rem, 1.2rem + 2.6vw, 3.5rem)", { lineHeight: "1.08" }],
      "display-sm": ["clamp(1.6rem, 1.1rem + 1.7vw, 2.5rem)", { lineHeight: "1.2" }],
    },
    extend: {
      colors: {
        plane: "var(--plane)",
        surface: "var(--surface)",
        "surface-2": "var(--surface-2)",
        ink: "var(--ink)",
        "ink-2": "var(--ink-2)",
        "ink-3": "var(--ink-3)",
        line: "var(--line)",
        "line-2": "var(--line-2)",
        accent: "var(--accent)",
        "accent-ink": "var(--accent-ink)",
        "accent-soft": "var(--accent-soft)",
        "accent-soft-ink": "var(--accent-soft-ink)",
        good: "var(--good)",
        "good-ink": "var(--good-ink)",
        "good-bg": "var(--good-bg)",
        "good-line": "var(--good-line)",
        warn: "var(--warn)",
        "warn-ink": "var(--warn-ink)",
        "warn-bg": "var(--warn-bg)",
        "warn-line": "var(--warn-line)",
        bad: "var(--bad)",
        "bad-ink": "var(--bad-ink)",
        "bad-bg": "var(--bad-bg)",
        "bad-line": "var(--bad-line)",
        deemph: "var(--deemph)",
        // The landing page's dark bands -- see styles/tokens.css.
        band: "var(--band)",
        "band-2": "var(--band-2)",
        "band-ink": "var(--band-ink)",
        "band-ink-2": "var(--band-ink-2)",
      },
      borderColor: {
        DEFAULT: "var(--line)",
        soft: "var(--border)",
      },
      spacing: {
        s1: "var(--s1)",
        s2: "var(--s2)",
        s3: "var(--s3)",
        s4: "var(--s4)",
        s5: "var(--s5)",
        s6: "var(--s6)",
        s7: "var(--s7)",
      },
      borderRadius: {
        sm: "var(--r-sm)",
        DEFAULT: "var(--r)",
        lg: "var(--r-lg)",
        pill: "var(--r-pill)",
      },
      boxShadow: {
        DEFAULT: "var(--shadow)",
        card: "var(--shadow)",
        lift: "0 10px 30px rgba(16,18,23,.10)",
      },
      fontFamily: {
        sans: "var(--font)",
        mono: "var(--mono)",
      },
      maxWidth: {
        read: "var(--measure-read)",
        app: "var(--measure)",
      },
    },
  },
  plugins: [],
};
