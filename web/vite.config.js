import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The app is served from 5173; the ticketing system answers on 8000. A fetch
// straight across would be cross-origin and blocked, and the Python server
// sends no CORS headers -- so requests to /api are proxied instead. That keeps
// the browser on one origin, needs no change to serve.py, and means the fetch
// calls in this app are written as plain relative paths, exactly as they would
// be if the two were ever served together.
const api = {
  target: "http://127.0.0.1:8000",
  changeOrigin: true,
};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: false,
    open: false,
    proxy: { "/api": api },
    // The design tokens are imported from shared/ui.css, which sits above this
    // directory; Vite will not read outside its root without being told.
    fs: { allow: [".."] },
  },
  preview: { port: 4173, proxy: { "/api": api } },
});
