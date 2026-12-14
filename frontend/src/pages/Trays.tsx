import { useEffect, useState } from "react";
import { api, fmt, METHOD_LABEL, type Tray } from "../api";

export default function Trays() {
  const [trays, setTrays] = useState<Tray[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.trays(100).then(setTrays).catch((e) => setError(e.message));
  }, []);

  async function weigh(t: Tray) {
    const v = window.prompt(`${t.name}: grams of food on the kitchen scale (empty plate subtracted, bones included). ` +
      "Leave empty to take it out of the scale check.", t.weighed_g != null ? String(t.weighed_g) : "");
    if (v == null) return;
    const g = v.trim() === "" ? null : Number(v);
    if (g != null && (!Number.isFinite(g) || g < 0)) return setError("Enter grams of food, 0 or more.");
    try {
      const updated = await api.setWeighed(t.id, g);
      setTrays((ts) => ts?.map((x) => (x.id === t.id ? updated : x)) ?? null);
    } catch (e) {
      setError((e as Error).message);
    }
  }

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
      <div className="row">
        <div>
          <h1>Tray log</h1>
          <p className="sub" style={{ margin: 0 }}>Scanned trays, newest first. Simulated demo trays aren't listed.</p>
        </div>
        <div className="spacer" />
        <button className="btn small" onClick={() => api.exportCsv().catch((e) => setError((e as Error).message))}
          title="Every real tray as a spreadsheet: for reports, and as a backup of the measurements">
          Download CSV
        </button>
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
              {t.photo_url ? (
                <a href={t.photo_url} target="_blank" rel="noreferrer" aria-label={`Open the photo of tray ${t.id} full size`}>
                  <img className="thumb" src={t.photo_url} alt="" loading="lazy" />
                </a>
              ) : <div className="thumb" />}
              <div>
                <div style={{ fontWeight: 600 }}>{t.name}</div>
                <div style={{ color: "var(--ink-2)", fontSize: 13 }}>
                  {fmt.time(t.created_at)} · {METHOD_LABEL[t.method]}
                  {t.llm_leftover_g != null && <> · Vision AI said {fmt.g(t.llm_leftover_g)} g</>}
                  {t.weighed_g != null && <> · scale {fmt.g(t.weighed_g)} g, model {fmt.g(t.leftover_g)} g</>}
                </div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontWeight: 650 }}>{fmt.g(t.waste_g)} g</div>
                <div style={{ color: "var(--ink-2)", fontSize: 13 }}>{fmt.pct(t.waste_share)} of serving</div>
              </div>
              <div className="row tray-actions">
              {t.method === "model" && (
                <button className="btn small" onClick={() => weigh(t)} aria-label={`Scale weight for ${t.name} tray`}
                  title="For the weekly scale check: the kitchen scale's grams for this plate">
                  {t.weighed_g != null ? "Scale ✓" : "Scale"}
                </button>
              )}
              <button className="btn small" onClick={() => remove(t)} aria-label={`Delete ${t.name} tray`}>
                Delete
              </button>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
