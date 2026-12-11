/**
 * Light and dark, sharing the mechanism the hand-written pages use.
 *
 * Same attribute (data-theme on <html>), same localStorage key ("ui-theme"),
 * same meaning: a stored value is an explicit choice and wins; no stored value
 * follows the system. Because both halves of the product read the same key, a
 * requester who picks dark here finds the portal dark too.
 */
const KEY = "ui-theme";

export function storedTheme() {
  try {
    return localStorage.getItem(KEY);
  } catch {
    return null; // private browsing, or storage disabled
  }
}

export function systemPrefersDark() {
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

export function currentTheme() {
  return storedTheme() ?? (systemPrefersDark() ? "dark" : "light");
}

export function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    /* the page still works, the choice just will not survive a reload */
  }
  return theme;
}

export function applyStoredTheme() {
  document.documentElement.setAttribute("data-theme", currentTheme());
}
