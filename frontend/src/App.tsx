import { useEffect, useState } from "react";
import { api, type Health } from "./api";
import Dashboard from "./pages/Dashboard";
import Capture from "./pages/Capture";
import Trays from "./pages/Trays";
import Menu from "./pages/Menu";

const PAGES = [
  { hash: "#/", label: "Dashboard" },
  { hash: "#/capture", label: "Scan a tray" },
  { hash: "#/trays", label: "Tray log" },
  { hash: "#/menu", label: "Menu & portions" },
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
    api.health().then(setHealth).catch(() => setHealthError(true));
  }, []);

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [hash]);

  const page =
    hash === "#/capture" ? <Capture health={health} /> :
    hash === "#/trays" ? <Trays /> :
    hash === "#/menu" ? <Menu /> :
    <Dashboard />;

  return (
    <div className="app">
      <header className="topbar">
        <a href="#/" className="logo" style={{ color: "inherit", textDecoration: "none" }}>
          <Logo /> Platewise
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
            <span className={health.mass_model ? "on" : ""} title={health.mass_model ?? "No trained model loaded"}>
              Our model<span className="visually-hidden">{health.mass_model ? ": on" : ": off"}</span>
            </span>
            <span className={health.vision_llm ? "on" : ""} title={health.vision_llm ? "On" : "Off (no API key)"}>Vision AI</span>
          </div>
        )}
      </header>
      <main>
        {healthError && (
          <div className="banner error" role="alert">
            Can't reach the Platewise server. Check the connection and reload; if it persists, the server needs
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
