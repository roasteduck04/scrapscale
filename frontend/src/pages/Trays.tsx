import { useEffect, useState } from "react";
import { api, fmt, METHOD_LABEL, type Tray } from "../api";

export default function Trays() {
  const [trays, setTrays] = useState<Tray[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.trays(100).then(setTrays).catch((e) => setError(e.message));
  }, []);

  async function remove(t: Tray) {
    if (!confirm(`Delete this ${t.name} tray and its photo? This can't be undone.`)) return;
    try {
      await api.deleteTray(t.id);
      setTrays((ts) => ts?.filter((x) => x.id !== t.id) ?? null);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <div className="stack">
      <div>
        <h1>Tray log</h1>
        <p className="sub">Scanned trays, newest first. Simulated demo trays aren't listed.</p>
      </div>
      {error && <div className="banner error" role="alert">{error}</div>}
      <div className="card">
        {trays == null ? (
          <p className="sub">Loading…</p>
        ) : trays.length === 0 ? (
          <div className="empty">No scanned trays yet. <a href="#/capture">Scan one</a>.</div>
        ) : (
          trays.map((t) => (
            <div className="tray-row" key={t.id}>
              {t.photo_url ? <img className="thumb" src={t.photo_url} alt="" loading="lazy" /> : <div className="thumb" />}
              <div>
                <div style={{ fontWeight: 600 }}>{t.name}</div>
                <div style={{ color: "var(--ink-2)", fontSize: 13 }}>
                  {fmt.time(t.created_at)} · {METHOD_LABEL[t.method]}
                  {t.llm_leftover_g != null && <> · Vision AI said {fmt.g(t.llm_leftover_g)} g</>}
                </div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontWeight: 650 }}>{fmt.g(t.waste_g)} g</div>
                <div style={{ color: "var(--ink-2)", fontSize: 13 }}>{fmt.pct(t.waste_share)} of serving</div>
              </div>
              <button className="btn small hide-sm" onClick={() => remove(t)} aria-label={`Delete ${t.name} tray`}>
                Delete
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
