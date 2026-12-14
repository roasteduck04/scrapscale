import { useCallback, useEffect, useState } from "react";
import { api, fmt, type FramingSetup, type ScaleCheck } from "../api";

/** Site set-up a canteen does in the app: the weekly scale check and the framing check for its stand. */
export default function Setup() {
  return (
    <div className="stack">
      <div>
        <h1>Setup</h1>
        <p className="sub" style={{ margin: 0 }}>
          Checks that tune the model to this canteen, and the food cost for savings in S$. The checks use what staff already do at the tray return;
          no files or commands. Camera calibration (stand height) is a one-off in docs/DEPLOY.md.
        </p>
      </div>
      <ScaleCard />
      <FramingCard />
      <CostCard />
    </div>
  );
}

function ScaleCard() {
  const [rep, setRep] = useState<ScaleCheck | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    api.scaleCheck().then(setRep).catch((e) => setError((e as Error).message));
  }, []);

  const reload = () => api.scaleCheck().then(setRep).catch((e) => setError((e as Error).message));

  async function apply(reset: boolean) {
    if (!rep) return;
    const now = rep.current_factor === 1 ? "no correction" : `× ${rep.current_factor.toFixed(3)}`;
    const next = reset ? (rep.env_factor === 1 ? "no correction" : `× ${rep.env_factor.toFixed(3)} (the server's setting)`)
      : `× ${rep.suggested_factor!.toFixed(3)}`;
    if (!window.confirm(`Change the correction from ${now} to ${next}? It replaces the current one, for every ` +
      "reading by this model: past trays are recalculated, and new scans use it.")) return;
    setBusy(true);
    try {
      setRep(await api.applyScale(reset, reset ? undefined : rep.suggested_factor));
      setError(null);
    } catch (e) {
      setError((e as Error).message);
      reload();  // e.g. more plates were weighed since the page loaded
    } finally {
      setBusy(false);
    }
  }

  async function unweigh(id: number) {
    if (!window.confirm("Take this plate out of the scale check? (The scan itself stays.)")) return;
    try {
      await api.setWeighed(id, null);
      reload();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const pctOff = rep?.factor ? Math.round(Math.abs(1 / rep.factor - 1) * 100) : 0;
  const applied = rep != null && rep.suggested_factor != null && rep.current_factor === rep.suggested_factor && rep.current_factor !== 1;
  return (
    <section className="card stack" aria-labelledby="scale-h">
      <div>
        <h2 id="scale-h" style={{ margin: 0 }}>Weekly scale check</h2>
        <p className="card-sub" style={{ margin: "4px 0 0" }}>
          Any model reads a new canteen a little high or low, and that doesn't average out over trays. Weigh about 20
          scanned plates a week on a kitchen scale (on the scan result: <em>Weighed it on the scale?</em>). The check
          adds up every week so far.
        </p>
      </div>
      {error && <div className="banner error" role="alert" style={{ margin: 0 }}>{error}</div>}
      {rep == null ? <p className="sub">Loading…</p> : (
        <>
          <div className="row">
            <span className="pill">{fmt.int(rep.plates)} weighed plate{rep.plates === 1 ? "" : "s"} read by this model</span>
            <span className="pill">
              Correction now: {rep.current_factor === 1 ? "none" : `× ${rep.current_factor.toFixed(3)}`}
            </span>
          </div>
          {!rep.ready ? (
            <p style={{ margin: 0 }}>
              {rep.min_plates - rep.plates} more weighed plate{rep.min_plates - rep.plates === 1 ? "" : "s"} before the
              first check (at least {rep.min_plates}; about 20 a week is better).
            </p>
          ) : (
            <>
              <table className="mini-table">
                <tbody>
                  <tr><th scope="row">Model{rep.current_factor !== 1 ? " before any correction" : ""} vs scale, on {rep.plates_fitted} plates{rep.fitted_on === "leftover_sized" ? ` read under ${rep.max_g} g` : ""}</th>
                    <td>off by {rep.mae_g} g on average, {rep.bias_g! >= 0 ? "+" : ""}{rep.bias_g} g bias</td></tr>
                  <tr><th scope="row">Correction factor (95% interval)</th>
                    <td>× {rep.factor?.toFixed(3)} ({rep.interval?.[0].toFixed(3)}–{rep.interval?.[1].toFixed(3)})</td></tr>
                  <tr><th scope="row">{!rep.clear_bias ? "If it were applied (not suggested yet)"
                    : applied ? "With the correction in use" : "With the correction"}, on plates it wasn't fitted on</th>
                    <td>off by {rep.mae_g_after} g, {rep.bias_g_after! >= 0 ? "+" : ""}{rep.bias_g_after} g bias</td></tr>
                </tbody>
              </table>
              <div className={`banner ${rep.clear_bias ? "warn" : "ok"}`} role="status" style={{ margin: 0 }}>
                <span>
                  {rep.clear_bias
                    ? `Uncorrected, the model reads this canteen about ${pctOff}% ${rep.factor! > 1 ? "low" : "high"}, clearly more than chance.` +
                      (rep.current_factor !== 1 ? ` Corrected: readings are × ${rep.current_factor.toFixed(3)}` +
                        (rep.applied_at ? ` since ${fmt.time(rep.applied_at)} (past trays recalculated).` : ".") : "")
                    : "No clear bias here yet: the factor's interval includes 1, so no correction is suggested." +
                      (rep.current_factor !== 1 ? ` Readings are still × ${rep.current_factor.toFixed(3)} until it's removed.` : "")}
                  {" "}The bias is known to about ±{rep.bias_known_to_g} g
                  {rep.more_plates_for_target
                    ? `; about ${rep.more_plates_for_target} more weighed plates would pin it to ±${rep.target_g} g.`
                    : ", which is enough: weigh a few plates now and then to catch changes."}
                </span>
              </div>
              <div className="btn-row" style={{ flexWrap: "wrap" }}>
                {rep.suggested_factor !== rep.current_factor && rep.suggested_factor !== 1 && (
                  <button className="btn primary" disabled={busy} onClick={() => apply(false)}>
                    Apply the correction (× {rep.suggested_factor?.toFixed(3)})
                  </button>
                )}
                {rep.set_in_app && (
                  <button className="btn" disabled={busy} onClick={() => apply(true)}>Remove the correction</button>
                )}
              </div>
            </>
          )}
          {rep.weighed.length > 0 && (
            <details>
              <summary>
                Weighed plates ({rep.weighed.length}
                {rep.weighed.some((p) => p.outlier) && `, ${rep.weighed.filter((p) => p.outlier).length} look wrong`})
              </summary>
              <p className="fine">
                A plate far off this canteen's usual ratio is flagged: often a wrong empty-plate weight, or cutlery or
                a tissue left on the scale. Remove it if so; the scan itself stays.
              </p>
              <table className="mini-table">
                <thead><tr><th>When</th><th>Dish</th><th>Scale</th><th>Model</th><th /></tr></thead>
                <tbody>
                  {rep.weighed.map((p) => (
                    <tr key={p.id} style={p.outlier ? { color: "var(--critical)" } : undefined}>
                      <td>{fmt.time(p.created_at)}</td><td>{p.name}</td>
                      <td>{fmt.g(p.weighed_g)} g</td><td>{fmt.g(p.reading_g)} g{p.outlier && " · check"}</td>
                      <td><button className="btn small" onClick={() => unweigh(p.id)}>Remove</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          )}
        </>
      )}
    </section>
  );
}

const PROBE_LABEL = {
  "closer_1.5x": "camera closer", "further_0.6x": "further away", tilted_35deg: "tilted", off_centre_25pct: "off centre",
} as const;

function FramingCard() {
  const [st, setSt] = useState<FramingSetup | null>(null);
  const [error, setError] = useState<string | null>(null);
  const load = useCallback(() => api.framingSetup().then((s) => { setSt(s); return s; }), []);
  useEffect(() => {
    load().catch((e) => setError((e as Error).message));
  }, [load]);
  useEffect(() => {  // follow a retrain running in the background
    if (st?.state !== "training") return;
    const t = window.setTimeout(() => load().catch(() => {}), 4000);
    return () => window.clearTimeout(t);
  }, [st, load]);

  async function start() {
    try {
      setSt(await api.startFramingSetup());
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function reset() {
    if (!window.confirm("Go back to the default check (trained on the dataset's camera)? It will warn on many normal photos here.")) return;
    try {
      setSt(await api.resetFramingSetup());
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  return (
    <section className="card stack" aria-labelledby="framing-h">
      <div>
        <h2 id="framing-h" style={{ margin: 0 }}>Framing check for this camera</h2>
        <p className="card-sub" style={{ margin: "4px 0 0" }}>
          Before reading a photo, a second small model asks "retake?" if the camera looks too close, too far or off
          the plate. Out of the box it knows the training dataset's camera, so at a new canteen it warns on most
          normal photos. Retrain it on this stand's own photos (no labels needed); afterwards it mainly notices when
          the camera has moved. It doesn't replace mounting the camera straight down.
        </p>
      </div>
      {error && <div className="banner error" role="alert" style={{ margin: 0 }}>{error}</div>}
      {st == null ? <p className="sub">Loading…</p> : !st.available ? (
        <p style={{ margin: 0 }}>The loaded model has no framing check.</p>
      ) : (
        <>
          <div className="row">
            <span className="pill">Now using: {st.source === "site" ? "this stand's own check" : "the dataset's default check"}</span>
            <span className="pill">{fmt.int(st.photos)} saved tray photo{st.photos === 1 ? "" : "s"} from this stand</span>
          </div>
          {st.in_use.scans >= 10 && (() => {
            const share = st.in_use.saved_despite_warning / st.in_use.scans;
            const high = share > st.retrain_above;
            return (
              <div className={`banner ${high ? "warn" : "ok"}`} role="status" style={{ margin: 0 }}>
                <span>
                  {st.in_use.since ? `Since it was retrained (${fmt.time(st.in_use.since)})` : "So far"}, {fmt.pct(share)} of{" "}
                  {fmt.int(st.in_use.scans)} scans got a "retake?" warning and were saved anyway.{" "}
                  {high
                    ? st.source === "site"
                      ? "That's high for photos staff judged fine: retrain on more photos, or check the stand hasn't moved."
                      : "Expected before retraining: retrain it below."
                    : "That's in the normal range."}
                </span>
              </div>
            );
          })()}
          {st.photo_days === 0 ? (
            <p style={{ margin: 0 }}>Tray photos aren't kept at this canteen (PLATE_PHOTO_DAYS=0), so there is nothing to retrain on.</p>
          ) : st.state === "training" ? (
            <div className="banner warn" role="status" style={{ margin: 0 }}>
              <span>Retraining on {st.photos_used} photos… a few minutes on a laptop. Scanning keeps working meanwhile.</span>
            </div>
          ) : (
            <>
              {st.photos < st.recommended && (
                <p style={{ margin: 0 }}>
                  Scan about {st.recommended} normal plates from the stand first ({st.recommended - st.photos} to go). If it asks to
                  retake a photo that looks fine, tap <em>Save anyway</em>. Tested on a fixed camera with 50 different plates,
                  retraining brought false warnings to about 6% (3–13% depending on which plates); with 20 it was less steady.
                </p>
              )}
              {st.source === "site" && (
                <p className="fine" style={{ margin: 0 }}>Photos the current check warned on are left out of a retrain.</p>
              )}
              <div className="btn-row" style={{ flexWrap: "wrap" }}>
                <button className={`btn ${st.photos >= st.recommended ? "primary" : ""}`} disabled={st.photos < st.minimum} onClick={start}>
                  Retrain on the latest {Math.min(st.photos, 120)} photos
                </button>
                {st.source === "site" && <button className="btn" onClick={reset}>Use the default check</button>}
              </div>
            </>
          )}
          {st.state === "error" && <div className="banner error" role="alert" style={{ margin: 0 }}>Retraining failed: {st.message}</div>}
          {st.state !== "error" && st.message && !(st.state === "done" && st.installed === false) && (
            <div className="banner warn" role="status" style={{ margin: 0 }}><span>{st.message}</span></div>
          )}
          {st.state === "done" && st.result && (
            <div className={`banner ${st.installed ? "ok" : "warn"}`} role="status" style={{ margin: 0 }}>
              <span>
                {st.installed ? "Done: the app now uses this stand's own check. " : `${st.message} `}
                On the {st.photos_used} photos it held out, it {st.installed ? "would warn" : "warned"} on{" "}
                {fmt.pct(st.result.untouched.warned)} of normal photos, and catch{st.installed ? "" : "es"}{" "}
                {(Object.keys(PROBE_LABEL) as (keyof typeof PROBE_LABEL)[])
                  .map((k) => `${fmt.pct(st.result![k].warned)} ${PROBE_LABEL[k]}`).join(", ")}.
                {(st.photos_used ?? 0) < st.recommended && " With fewer than 50 plates, expect the real rate to vary more than this."}
              </span>
            </div>
          )}
        </>
      )}
    </section>
  );
}

/** Ingredient cost per kg, so the dashboard's savings show in S$ as well as kg. */
function CostCard() {
  const [v, setV] = useState("");
  const [msg, setMsg] = useState<string | null>(null);
  useEffect(() => {
    api.foodCost().then((r) => setV(r.food_cost_per_kg == null ? "" : String(r.food_cost_per_kg))).catch(() => {});
  }, []);
  async function save(e: React.FormEvent) {
    e.preventDefault();
    try {
      const r = await api.setFoodCost(v === "" ? null : Number(v));
      setMsg(r.food_cost_per_kg == null ? "Savings show in kg only." : "Savings now also show in S$.");
    } catch (err) {
      setMsg((err as Error).message);
    }
  }
  return (
    <section className="card stack" aria-labelledby="cost-h">
      <h2 id="cost-h" style={{ margin: 0 }}>Food cost</h2>
      <p className="card-sub" style={{ margin: 0 }}>
        What a kg of food costs the stalls in ingredients, on average. The dashboard then shows each
        suggestion's saving in S$ a week. Leave it empty for kg only.
      </p>
      <form className="row" style={{ alignItems: "flex-end" }} onSubmit={save}>
        <div className="field"><label htmlFor="cost">S$ per kg</label>
          <input id="cost" type="number" inputMode="decimal" min={0} step="any" value={v}
            onChange={(e) => setV(e.target.value)} /></div>
        <button className="btn primary small" type="submit">Save</button>
      </form>
      {msg && <p className="fine" role="status" style={{ margin: 0 }}>{msg}</p>}
    </section>
  );
}
