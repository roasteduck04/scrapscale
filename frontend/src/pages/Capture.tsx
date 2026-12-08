import { useEffect, useRef, useState } from "react";
import { api, fmt, LEFTOVER_LABEL, METHOD_LABEL, type Health, type LeftoverKind, type MenuItem, type Tray } from "../api";
import { CameraIcon, CheckIcon, InfoIcon } from "../icons";

/** Shrink phone photos before upload: 12 MB in, ~300 KB out, same information for the model. */
async function downscale(file: File, max = 1600): Promise<Blob> {
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const scale = Math.min(1, max / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext("2d")!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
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
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    api.menu().then(setMenu).catch((e) => setError(e.message));
  }, []);
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  const canDetectDish = !!health?.vision_llm;
  const canEstimate = !!(health?.mass_model || health?.vision_llm);
  const amountByHand = manual || (health != null && !canEstimate);

  function pick(f: File | undefined) {
    if (!f) return;
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  }

  async function submit(clean = false) {
    // A clean plate needs no photo once the dish is picked: there's nothing to estimate.
    if (!file && !(clean && dishId)) return;
    setBusy(true);
    setError(null);
    try {
      const photo = file ? await downscale(file) : null;
      const tray = await api.addTray(photo, {
        menuItemId: dishId ? Number(dishId) : undefined,
        // A clean plate is recorded as exactly zero: the photo model always sees a little "food"
        // (sauce, crumbs, the plate pattern), which would otherwise add false waste.
        leftoverFraction: clean ? 0 : amountByHand ? fraction : undefined,
        mostlyLeft: clean ? undefined : mostlyLeft ?? undefined,
      });
      setResult(tray);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  function next() {
    setFile(null);
    setPreview(null);
    setResult(null);
    setDishId("");
    setManual(false);
    setMostlyLeft(null);
    input.current?.click();
  }

  const ready = !!file && (canDetectDish || dishId !== "");

  return (
    <div className="stack" style={{ maxWidth: 640, margin: "0 auto" }}>
      <div>
        <h1>Scan a tray</h1>
        <p className="sub">Photograph the plate from straight above, with the whole plate in frame.</p>
      </div>

      {result ? (
        <Result tray={result} onNext={next} onChange={setResult} />
      ) : (
        <div className="card stack">
          <label className="dropzone" htmlFor="photo">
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
          <input
            ref={input} id="photo" type="file" accept="image/*" capture="environment" hidden
            onChange={(e) => pick(e.target.files?.[0])}
          />

          <div className="field">
            <label htmlFor="dish">Dish</label>
            <select id="dish" value={dishId} onChange={(e) => setDishId(e.target.value)}>
              <option value="">{canDetectDish ? "Detect automatically" : "Choose the dish…"}</option>
              {menu.map((m) => (
                <option key={m.id} value={m.id}>{m.name}</option>
              ))}
            </select>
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

function Result({ tray, onNext, onChange }: { tray: Tray; onNext: () => void; onChange: (t: Tray) => void }) {
  const share = Math.min(1, tray.waste_share);
  const [fixing, setFixing] = useState(false);
  const [fixError, setFixError] = useState<string | null>(null);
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
      {tray.photo_url && (
        <img src={tray.photo_url} alt="Analysed tray" style={{ borderRadius: 12, maxHeight: 320, objectFit: "cover" }} />
      )}
      <div className="row" style={{ color: "var(--good)" }}>
        <CheckIcon /> <span>Saved</span>
      </div>
      <div className="dish">{tray.name}</div>
      <div>
        <div style={{ fontSize: 30, fontWeight: 650 }}>
          {fmt.g(tray.waste_g)} g{" "}
          {tray.uncertainty_g != null && (
            <span style={{ fontSize: 18, color: "var(--ink-2)", fontWeight: 500 }}>± {fmt.g(tray.uncertainty_g)} g </span>
          )}
          <span style={{ fontSize: 16, color: "var(--ink-2)", fontWeight: 500 }}>left uneaten</span>
        </div>
        <div className="meter" aria-hidden="true"><div style={{ width: `${share * 100}%` }} /></div>
        <div style={{ color: "var(--ink-2)", fontSize: 14 }}>
          {fmt.pct(tray.waste_share)} of a {fmt.g(tray.portion_g)} g serving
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
      {tray.uncertainty_g != null && (
        <p style={{ margin: 0, color: "var(--ink-2)", fontSize: 13 }}>
          ± is the model's typical error at this reading on held-out test plates. Per-dish totals over many
          trays are much tighter than one plate.
          {tray.typical_bias_g != null && Math.abs(tray.typical_bias_g) >= 5 && (
            <>
              {" "}At this reading it tended to read about {fmt.g(Math.abs(tray.typical_bias_g))} g{" "}
              {tray.typical_bias_g > 0 ? "high" : "low"}; that doesn't average out, so the weekly scale check
              measures it for this canteen.
            </>
          )}
        </p>
      )}
      {tray.notes && <p style={{ margin: 0, color: "var(--ink-2)" }}>{tray.notes}</p>}
      <button className="btn primary" onClick={onNext}>Scan the next tray</button>
    </div>
  );
}
