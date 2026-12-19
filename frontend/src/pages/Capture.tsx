import { lazy, Suspense, useEffect, useRef, useState } from "react";
import { api, ApiError, DEMO, fmt, LEFTOVER_LABEL, METHOD_LABEL, type FramingProblem, type Health, type LeftoverKind, type MenuItem, type Tray } from "../api";
import { CameraIcon, CheckIcon, InfoIcon } from "../icons";

// only in the web demo, where a visitor has no tray return to photograph
const Samples = DEMO ? lazy(async () => {
  const demo = await import("../demo");
  const { samples } = await demo.recording();
  return { default: ({ onPick }: { onPick: (f: File) => void }) => <demo.DemoSamples samples={samples} onPick={onPick} /> };
}) : null;

/** Shrink phone photos before upload: 12 MB in, ~300 KB out, same information for the model. */
async function downscale(file: File, max = 1600): Promise<Blob> {
  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch {
    throw new Error("This photo's format can't be read here (e.g. HEIC on a computer). Take it with the camera, or use a JPEG.");
  }
  const scale = Math.min(1, max / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext("2d")!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close(); // a 12 MP bitmap is ~48 MB: free it now, not at the next garbage collection
  return new Promise((resolve, reject) =>
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("could not encode photo"))), "image/jpeg", 0.88),
  );
}

export default function Capture({ health }: { health: Health | null }) {
  const [menu, setMenu] = useState<MenuItem[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [dishId, setDishId] = useState<string>("");
  const [manual, setManual] = useState(false);
  const [fraction, setFraction] = useState(0.25);
  const [mostlyLeft, setMostlyLeft] = useState<LeftoverKind | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Tray | null>(null);
  const [framing, setFraming] = useState<FramingProblem | null>(null);
  const [week, setWeek] = useState<Record<number, number>>({});
  // Trays per dish per week the dashboard needs before it gives advice (from the server: stats.MIN_TRAYS).
  const [quota, setQuota] = useState(30);
  // dishes whose serving just changed: today's scans against the daily target of the before/after check
  const [today, setToday] = useState<Record<number, number>>({});
  const [perDay, setPerDay] = useState(20);
  const input = useRef<HTMLInputElement>(null);

  // Real trays only, counted back 7 days from now (simulated demo history doesn't count).
  const loadWeek = () =>
    api.quota().then((q) => {
      setWeek(Object.fromEntries(Object.entries(q.per_dish).map(([k, v]) => [Number(k), v])));
      setQuota(q.needed_per_week);
      setToday(Object.fromEntries(Object.entries(q.daily_target_today ?? {}).map(([k, v]) => [Number(k), v])));
      setPerDay(q.needed_per_day ?? 20);
    }).catch(() => {});
  useEffect(() => {
    api.menu().then(setMenu).catch((e) => setError(e.message));
    loadWeek();
  }, []);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);
  useWakeLock();

  const canDetectDish = !!health?.vision_llm;
  // While the model loads after a restart (~15 s) a scan simply waits for it, so it still counts.
  const canEstimate = !!(health?.mass_model || health?.vision_llm || health?.loading);
  const amountByHand = manual || (health != null && !canEstimate);

  function pick(f: File | undefined) {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError(null);
    setFraming(null);
  }

  async function submit(clean = false, ignoreFraming = false) {
    // A clean plate needs no photo once the dish is picked: there's nothing to estimate.
    if (!file && !(clean && dishId)) return;
    setBusy(true);
    setError(null);
    setFraming(null);
    try {
      const photo = file ? await downscale(file) : null;
      const tray = await api.addTray(photo, {
        menuItemId: dishId ? Number(dishId) : undefined,
        // A clean plate is recorded as exactly zero: the photo model always sees a little "food"
        // (sauce, crumbs, the plate pattern), which would otherwise add false waste.
        leftoverFraction: clean ? 0 : amountByHand ? fraction : undefined,
        mostlyLeft: clean ? undefined : mostlyLeft ?? undefined,
        ignoreFraming,
      });
      setResult(tray);
      loadWeek();
    } catch (e) {
      // 409: the photo looks badly framed; nothing was saved. Offer a retake (or saving it anyway).
      if (e instanceof ApiError && e.status === 409 && e.body && typeof e.body === "object" && "framing" in e.body) {
        setFraming(e.body as FramingProblem);
      } else {
        setError((e as Error).message);
      }
    } finally {
      setBusy(false);
    }
  }

  function next() {
    // Keep the dish: staff usually scan a run of plates from the same stall.
    setFile(null);
    setPreview(null);
    setResult(null);
    setFraming(null);
    setManual(false);
    setMostlyLeft(null);
    if (input.current) input.current.value = "";  // so the same file chosen again still counts as a change
    if (!DEMO) input.current?.click();
  }

  const ready = !!file && (canDetectDish || dishId !== "");

  return (
    <div className="stack" style={{ maxWidth: 640, margin: "0 auto" }}>
      <div>
        <h1>Scan a tray</h1>
        <p className="sub">Photograph the plate from straight above, with the whole plate in frame.</p>
      </div>

      {/* Outside the result/form switch: "Scan the next tray" and Undo open the camera straight away, so
          the input must exist while the result is showing. */}
      <input
        ref={input} id="photo" type="file" accept="image/*" capture="environment" className="visually-hidden" tabIndex={-1}
        onChange={(e) => { pick(e.target.files?.[0]); if (DEMO) import("../demo").then((d) => d.ownPhoto()); }}
      />
      {result ? (
        <Result tray={result} preview={preview} onNext={next} onChange={setResult} onUndone={() => {
          // back to the form with the dish kept, ready for a retake
          setResult(null);
          loadWeek();
          if (!DEMO) input.current?.click();
        }} />
      ) : (
        <div className="card stack">
          {Samples && <Suspense fallback={null}><Samples onPick={pick} /></Suspense>}
          <label className="dropzone" htmlFor="photo" tabIndex={0} role="button" aria-label={preview ? "Retake or choose another photo" : "Take or choose a photo"}
            onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.current?.click(); } }}>
            {preview ? (
              <img src={preview} alt="Selected tray" />
            ) : (
              <div className="hint">
                <CameraIcon />
                <strong>Take or choose a photo</strong>
                On a phone this opens the camera.
              </div>
            )}
          </label>

          <div className="field">
            <span className="label-text" id="dish-label">Dish</span>
            <div className="chips dishes" role="radiogroup" aria-labelledby="dish-label">
              {canDetectDish && (
                <button type="button" role="radio" aria-checked={dishId === ""}
                  className={dishId === "" ? "chip on" : "chip"} onClick={() => setDishId("")}>
                  Detect automatically
                </button>
              )}
              {menu.length === 0 && (
                <span className="fine">No dishes yet: add them on <a href="#/menu">Menu &amp; portions</a> first.</span>
              )}
              {menu.map((m) => (
                <button key={m.id} type="button" role="radio" aria-checked={dishId === String(m.id)}
                  className={dishId === String(m.id) ? "chip on" : "chip"} onClick={() => setDishId(String(m.id))}>
                  {m.name}
                  {today[m.id] != null ? (
                    <span className="quota" title={`Picked for a pilot change, or its serving just changed: scan about ${perDay} a day so "Did it work?" can tell`}>
                      {today[m.id]}/{perDay} today
                    </span>
                  ) : (
                    <span className="quota" title={`Trays of this dish scanned in the last 7 days; ${quota} a week is enough for portion advice`}>
                      {(week[m.id] ?? 0) >= quota ? `${week[m.id]} ✓` : `${week[m.id] ?? 0}/${quota}`}
                    </span>
                  )}
                </button>
              ))}
            </div>
            <details className="fine">
              <summary style={{ cursor: "pointer" }}>What do the numbers mean?</summary>
              This week's scans of each dish: about {quota} a week is enough for advice ("today"
              marks a dish picked for a change or just changed: about {perDay} a day of it). In today's scanning slot, scan every tray, finished
              plates too, so the sample is typical; rotate the slot through the service on different days.
            </details>
          </div>

          <div className="field">
            <span className="label-text" id="left-label">What's mostly left? <span className="fine">(optional)</span></span>
            <div className="chips" role="radiogroup" aria-labelledby="left-label">
              {(Object.keys(LEFTOVER_LABEL) as LeftoverKind[]).map((k) => (
                <button key={k} type="button" role="radio" aria-checked={mostlyLeft === k}
                  className={mostlyLeft === k ? "chip on" : "chip"}
                  onClick={() => setMostlyLeft(mostlyLeft === k ? null : k)}>
                  {LEFTOVER_LABEL[k]}
                </button>
              ))}
            </div>
          </div>

          {amountByHand ? (
            <div className="field">
              <label htmlFor="amount">How much of the serving is left? {fmt.pct(fraction)}</label>
              <input id="amount" type="range" min={0} max={1} step={0.05} value={fraction}
                onChange={(e) => setFraction(Number(e.target.value))} />
              {!canEstimate && (
                <div className="row" style={{ color: "var(--ink-2)", fontSize: 13 }}>
                  <InfoIcon /> No estimator is running, so the amount is entered by hand.
                </div>
              )}
            </div>
          ) : (
            <button className="linkbtn" style={{ alignSelf: "flex-start" }} onClick={() => setManual(true)}>
              Enter the amount by hand instead
            </button>
          )}

          {error && <div className="banner error" role="alert">{error}</div>}
          {framing && (
            <div className="banner warn framing" role="alert">
              <div className="stack" style={{ gap: 8 }}>
                <strong>Retake this photo?</strong>
                <span>{framing.message} Not saved yet: a photo like this can be read far off (it read {fmt.g(framing.reading_g)} g).</span>
                {health?.framing_source === "default" && (
                  <span className="fine">This check hasn't been retrained for this camera yet, so it may also warn on normal photos: tap Save anyway for those, and retrain it on the <a href="#/setup">Setup</a> page once about 50 are saved.</span>
                )}
                <div className="btn-row">
                  <button className="btn primary small" onClick={() => input.current?.click()}>Retake photo</button>
                  <button className="btn small" disabled={busy} onClick={() => submit(false, true)}>Save anyway</button>
                </div>
              </div>
            </div>
          )}
          {!ready && !busy && (
            <p className="fine" style={{ margin: 0 }}>
              {!file ? "Take a photo" : "Pick the dish"} to analyse{!file && dishId ? ", or tap Clean plate if nothing is left" : ""}.
            </p>
          )}

          <div className="btn-row">
            <button className="btn primary" disabled={!ready || busy} onClick={() => submit()}>
              {busy ? "Analysing…" : "Analyse tray"}
            </button>
            <button className="btn" disabled={!(dishId || (file && canDetectDish)) || busy} onClick={() => submit(true)}
              title="Nothing edible left: record zero waste">
              Clean plate
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

/** Keep a mounted phone's screen on while the scan page is open (where the browser allows it). */
function useWakeLock() {
  useEffect(() => {
    let lock: WakeLockSentinel | null = null;
    const take = () => {
      if (document.visibilityState === "visible" && "wakeLock" in navigator)
        navigator.wakeLock.request("screen").then((l) => { lock = l; }).catch(() => {});
    };
    take();
    document.addEventListener("visibilitychange", take);
    return () => {
      document.removeEventListener("visibilitychange", take);
      lock?.release().catch(() => {});
    };
  }, []);
}

function Result({ tray, preview, onNext, onChange, onUndone }: {
  tray: Tray; preview: string | null; onNext: () => void; onChange: (t: Tray) => void; onUndone: () => void;
}) {
  const share = Math.min(1, tray.waste_share);
  // what the leftover cost in ingredients, when the site set a cost per kg (Setup page)
  const [cost, setCost] = useState<number | null>(null);
  useEffect(() => { api.foodCost().then((r) => setCost(r.food_cost_per_kg)).catch(() => {}); }, []);
  const [fixing, setFixing] = useState(false);
  const [fixError, setFixError] = useState<string | null>(null);
  async function undo() {
    setFixing(true);
    try {
      await api.undoTray(tray.id);
      onUndone();
    } catch (e) {
      setFixError((e as Error).message);
    } finally {
      setFixing(false);
    }
  }
  async function markClean() {
    setFixing(true);
    try {
      onChange(await api.markClean(tray.id));
    } catch (e) {
      setFixError((e as Error).message);
    } finally {
      setFixing(false);
    }
  }
  return (
    <div className="card stack result">
      {(tray.photo_url || preview) && (
        // the stored photo, or (when the site keeps no photos, as in the demo) the one just taken
        <img src={tray.photo_url ?? preview!} alt="Analysed tray" style={{ borderRadius: 12, maxHeight: 320, objectFit: "contain", background: "#111" }} />
      )}
      <div className="row" style={{ color: "var(--good)" }}>
        <CheckIcon /> <span>Saved</span>
      </div>
      <div className="dish">{tray.name}</div>
      <div>
        <div style={{ fontSize: 30, fontWeight: 650 }}>
          {fmt.g(tray.waste_g)} g{" "}
          <span style={{ fontSize: 16, color: "var(--ink-2)", fontWeight: 500 }}>left uneaten</span>
        </div>
        {tray.waste_range_g && (
          <div style={{ color: "var(--ink-2)", fontSize: 15 }}>
            likely {fmt.g(tray.waste_range_g[0])}–{fmt.g(tray.waste_range_g[1])} g <span className="fine">(80% range)</span>
          </div>
        )}
        <div className="meter" aria-hidden="true"><div style={{ width: `${share * 100}%` }} /></div>
        <div style={{ color: "var(--ink-2)", fontSize: 14 }}>
          {fmt.pct(tray.waste_share)} of a {fmt.g(tray.portion_g)} g serving
          {cost != null && tray.waste_g > 0 && <> · ≈ S${(tray.waste_g / 1000 * cost).toFixed(2)} of food</>}
        </div>
      </div>
      <div className="row">
        <span className="pill">Amount: {METHOD_LABEL[tray.method]}</span>
        <span className="pill">Dish: {tray.dish_method === "vision_llm" ? "Vision AI" : "Chosen by hand"}</span>
        {tray.llm_leftover_g != null && <span className="pill">Vision AI estimate: {fmt.g(tray.llm_leftover_g)} g</span>}
      </div>
      {tray.looks_clean && (
        <div className="banner warn" role="status">
          <span>
            This reads close to what the model sees on an empty plate here. If nothing edible is left, record it
            as clean.
          </span>
          <button className="btn small" disabled={fixing} onClick={markClean}>It's clean: record zero</button>
        </div>
      )}
      {fixError && <div className="banner error" role="alert">{fixError}</div>}
      {tray.waste_range_g && (
        <p style={{ margin: 0, color: "var(--ink-2)", fontSize: 13 }}>
          On test plates like its training photos, the true amount fell inside this range 4 times in 5; on another
          kitchen's real leftovers, about 2 times in 3 until that kitchen's scale check was applied (then 7 in 10).
          One plate is rough; the dashboard's dish averages over many trays are much closer.
        </p>
      )}
      {tray.notes && <p style={{ margin: 0, color: "var(--ink-2)" }}>{tray.notes}</p>}
      {tray.method === "model" && <WeighBox tray={tray} onChange={onChange} />}
      <div className="btn-row">
        <button className="btn primary" onClick={onNext}>Scan the next tray</button>
        {tray.method !== "simulated" && (
          <button className="btn" disabled={fixing} onClick={undo}
            title="Wrong dish or a bad photo? Deletes this scan so you can take it again">
            Undo scan
          </button>
        )}
      </div>
    </div>
  );
}


/** The weekly scale check: staff weigh some scanned plates on a kitchen scale and type the grams here. */
function WeighBox({ tray, onChange }: { tray: Tray; onChange: (t: Tray) => void }) {
  const [open, setOpen] = useState(false);
  const [reading, setReading] = useState("");
  // per dish, kept on the server so every phone at the tray return uses it (hawker plates and bowls
  // differ by 100 g or more)
  // (a 0 is never kept: "zeroed this time" says nothing about the next person's scale)
  const [tare, setTare] = useState(() => (tray.plate_g ? String(tray.plate_g) : ""));
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // a blank plate weight is not 0 g: a 250 g leftover in a 150 g bowl would go in as 400 g of food
  const food = reading === "" || tare === "" ? null : Number(reading) - Number(tare);

  async function save(e: React.FormEvent) {
    e.preventDefault();
    if (food == null || !Number.isFinite(food) || food < 0) {
      setError(tare === "" ? "Type the empty plate's weight (0 if you zeroed the scale with the empty plate on it)."
        : "The scale reading must be at least the empty plate's weight.");
      return;
    }
    // far from the reading: more likely a wrong plate weight or cutlery left on than a model miss
    const off = Math.abs(food - tray.leftover_g);
    if (off > 60 && (food > 2.5 * tray.leftover_g + 20 || food < 0.4 * tray.leftover_g - 20) &&
      !window.confirm(`${fmt.g(food)} g of food is far from the model's ${fmt.g(tray.leftover_g)} g (bones included). Is the empty plate ` +
        `really ${fmt.g(Number(tare || 0))} g, and are cutlery, tissues and cups off the scale? OK to save it as it is.`)) return;
    setBusy(true);
    try {
      onChange(await api.setWeighed(tray.id, Math.round(food * 10) / 10, Number(tare)));
      setOpen(false);
      setError(null);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (tray.weighed_g != null) {
    return (
      <div className="banner ok" role="status">
        <span>
          Weighed: {fmt.g(tray.weighed_g)} g of food on the scale; the model read {fmt.g(tray.leftover_g)} g
          {tray.leftover_g !== tray.waste_g ? " (bones included, like the scale)" : ""}. It counts towards this
          week's <a href="#/setup">scale check</a>.
        </span>
      </div>
    );
  }
  if (!open) {
    return (
      <button className="btn small" style={{ alignSelf: "flex-start" }} onClick={() => setOpen(true)}
        title="About 20 weighed plates a week tell the app how far off it reads at this canteen">
        Weighed it on the scale? Add the grams
      </button>
    );
  }
  return (
    <form className="card stack" style={{ padding: 14, gap: 10, boxShadow: "none" }} onSubmit={save}>
      <div className="row" style={{ alignItems: "flex-end" }}>
        <div className="field"><label htmlFor="w-read">Scale: plate with leftovers, g</label>
          <input id="w-read" type="number" inputMode="decimal" min={0} step="any" autoFocus required value={reading}
            onChange={(e) => setReading(e.target.value)} /></div>
        <div className="field"><label htmlFor="w-tare">Empty plate or bowl, g (0 if the scale was zeroed with it; a weight is kept for this dish)</label>
          <input id="w-tare" type="number" inputMode="decimal" min={0} step="any" required value={tare}
            onChange={(e) => setTare(e.target.value)} /></div>
        <button className="btn primary small" type="submit" disabled={busy}>Save</button>
      </div>
      <span className="fine">
        {food != null && Number.isFinite(food) && food >= 0
          ? `${fmt.g(Number(reading))} − ${fmt.g(Number(tare || 0))} g plate = ${fmt.g(food)} g of food (bones included). ` : ""}
        Weigh the plate as it came back, before scraping it, with cutlery, tissues and cups taken off.
      </span>
      {error && <div className="banner error" role="alert" style={{ margin: 0 }}>{error}</div>}
    </form>
  );
}
