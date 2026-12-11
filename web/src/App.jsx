import { BrowserRouter, Routes, Route } from "react-router-dom";
import Nav from "./sections/Nav.jsx";
import Footer from "./sections/Footer.jsx";
import Landing from "./pages/Landing.jsx";
import Submit from "./pages/Submit.jsx";
import Track from "./pages/Track.jsx";
import NotFound from "./pages/NotFound.jsx";

/**
 * The requester's half of the system: the page that explains it, the form
 * that opens a ticket, and the page that reports on one.
 *
 * The staff side -- the queue, the model console, the findings -- is still
 * served by the Python application, and linked to rather than reimplemented.
 */
export default function App() {
  return (
    <BrowserRouter>
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:left-s4 focus:top-s4 focus:z-[60] focus:rounded-sm focus:bg-surface focus:px-s4 focus:py-s2 focus:font-semibold focus:text-ink"
      >
        Skip to content
      </a>
      <div className="flex min-h-full flex-col">
        <Nav />
        <main id="main" className="flex-1">
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route path="/submit" element={<Submit />} />
            <Route path="/track" element={<Track />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        </main>
        <Footer />
      </div>
    </BrowserRouter>
  );
}
