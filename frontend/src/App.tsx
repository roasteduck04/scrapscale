import { lazy, Suspense, useEffect, useState } from "react";
import { api, DEMO, type Health } from "./api";
import Capture from "./pages/Capture";
import Trays from "./pages/Trays";
import Menu from "./pages/Menu";
import Setup from "./pages/Setup";

// The dashboard pulls in the charting library; a phone at the tray return only needs the scan page.
const Dashboard = lazy(() => import("./pages/Dashboard"));

const PAGES = [
  { hash: "#/", label: "Dashboard" },
  { hash: "#/capture", label: "Scan a tray" },
  { hash: "#/trays", label: "Tray log" },
  { hash: "#/menu", label: "Menu & portions" },
  { hash: "#/setup", label: "Setup" },
] as const;

function useHash() {
  const [hash, setHash] = useState(window.location.hash || "#/");
  useEffect(() => {
    const on = () => setHash(window.location.hash || "#/");
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return hash;
}

export function Logo() {
  return (
    <svg width="28" height="28" viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="16" cy="16" r="14" fill="var(--brand)" />
      <circle cx="16" cy="16" r="9" fill="none" stroke="var(--brand-ink)" strokeWidth="2" />
      <path d="M12 17c1.5 2 6.5 2 8 0" stroke="var(--brand-ink)" strokeWidth="2" fill="none" strokeLinecap="round" />
    </svg>
  );
}

export default function App() {
  const hash = useHash();
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState(false);

  useEffect(() => {
    // While the model is still loading after a restart, ask again until it's ready.
    let timer: number | undefined;
    const poll = () => api.health().then((h) => {
      setHealth(h);
      if (h.loading) timer = window.setTimeout(poll, 3000);
    }).catch(() => setHealthError(true));
    poll();
    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [hash]);

  const page =
    hash === "#/capture" ? <Capture health={health} /> :
    hash === "#/trays" ? <Trays /> :
    hash === "#/menu" ? <Menu /> :
    hash === "#/setup" ? <Setup /> :
    <Suspense fallback={<p className="sub">Loading…</p>}><Dashboard /></Suspense>;

  return (
    <div className="app">
      <header className="topbar">
        <a href="#/" className="logo" style={{ color: "inherit", textDecoration: "none" }}>
          <Logo /> ScrapScale
        </a>
        <nav className="nav" aria-label="Main">
          {PAGES.map((p) => (
            <a key={p.hash} href={p.hash} aria-current={hash === p.hash ? "page" : undefined}>
              {p.label}
            </a>
          ))}
        </nav>
        {health && (
          <div className="status-dots" aria-label="Estimators">
            <span className={health.mass_model ? "on" : ""} title={health.loading ? "Loading the model…" : health.mass_model ?? "No trained model loaded"}>
              {health.loading ? "Model loading…" : DEMO ? "Recorded readings" : "Our model"}<span className="visually-hidden">{health.mass_model ? ": on" : ": off"}</span>
            </span>
            {health.vision_llm && <span className="on" title="On">Vision AI</span>}
          </div>
        )}
      </header>
      {DEMO && (
        <p className="demo-note" role="note">
          Web demo: the app's real screens with the model's recorded readings and simulated canteen data.{" "}
          <a href="https://github.com/roasteduck04/scrapscale">Get the full app</a>
        </p>
      )}
      <main>
        {healthError && (
          <div className="banner error" role="alert">
            Can't reach the ScrapScale server. Check the connection and reload; if it persists, the server needs
            restarting (see docs/DEPLOY.md).
          </div>
        )}
        {page}
      </main>
      <footer className="footer">
        Food-mass model data:{" "}
        <a href="https://github.com/google-research-datasets/Nutrition5k" target="_blank" rel="noreferrer">
          Nutrition5k
        </a>{" "}
        (Google Research, CC BY 4.0).
      </footer>
    </div>
  );
}
