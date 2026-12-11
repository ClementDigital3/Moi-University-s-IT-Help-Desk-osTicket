import React from "react";
import ReactDOM from "react-dom/client";

import "./index.css";
import { applyStoredTheme } from "./lib/theme.js";
import App from "./App.jsx";

// Before first paint, so the page does not flash the wrong theme.
applyStoredTheme();

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
