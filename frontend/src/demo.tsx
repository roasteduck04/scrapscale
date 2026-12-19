/** The web demo (GitHub Pages): the app's own screens, answered from responses recorded from the real server
 * by scripts/build_demo.py. Nothing is computed here that the server would compute from a photo: the sample
 * plates' readings are the shipped model's own, and the dashboard states were saved after really applying
 * each suggestion. Only loaded when built with VITE_DEMO=1. */
import type { MenuItem, Stats, Tray } from "./api";

export const REPO = "https://github.com/roasteduck04/scrapscale";
const BASE = import.meta.env.BASE_URL + "demo/";

export type Sample = { file: string; label: string; credit: string };
type Recorded = {
  samples: (Sample & { status: number; body: Record<string, unknown> })[];
  steps: { key: string; menu_item_id: number; kind: string; portion_g: number }[];
  get: Record<string, unknown>;
};

const load = <T,>(file: string): Promise<T> => fetch(BASE + file).then((r) => {
  if (!r.ok) throw new Error("the demo's data could not be loaded");
  return r.json();
});
let recorded: Promise<Recorded> | null = null;
export const recording = () => (recorded ??= load<Recorded>("recorded.json"));

let sample: string | null = null;          // the sample plate in the photo box; null: the visitor's own photo
const applied = new Set<string>();         // suggestions applied in this visit
const watching = new Set<number>();
let trays: Tray[] = [];                    // scans made in this visit, newest first
let nextId = 900001;

const reply = (body: unknown, status = 200) =>
  new Response(status === 204 ? null : JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
const notHere = (what: string) => reply({ detail: `${what} isn't part of the web demo. The full app does it: ${REPO}` }, 400);

const stateName = (r: Recorded) => r.steps.filter((s) => applied.has(s.key)).map((s) => s.key).join("+") || "start";
const states = new Map<string, Promise<{ menu: MenuItem[]; stats: Record<string, Stats> }>>();
async function state() {
  const name = stateName(await recording());
  if (!states.has(name)) states.set(name, load(`state-${name}.json`));
  return states.get(name)!;
}
const menuNow = async () => (await state()).menu.map((m) => ({
  ...m, watch_since: watching.has(m.id) ? new Date().toISOString() : null,
}) as MenuItem);

async function addTray(form: FormData): Promise<Response> {
  const r = await recording();
  const dish = (await menuNow()).find((m) => m.id === Number(form.get("menu_item_id")));
  if (!dish) return reply({ detail: "pick the dish first" }, 422);
  const fraction = form.get("leftover_fraction");
  const s = r.samples.find((x) => x.file === sample);
  let base: Partial<Tray> & Record<string, unknown>;
  if (fraction != null) {
    base = { leftover_g: Number(fraction) * dish.portion_g + (Number(fraction) ? dish.inedible_g : 0), method: "manual", waste_range_g: null };
  } else if (!s) {
    return notHere("Reading your own photo");
  } else {
    await new Promise((ok) => setTimeout(ok, 900)); // about what the model takes on a laptop
    if (s.status === 409 && !form.get("ignore_framing")) return reply({ detail: s.body }, 409);
    base = s.status === 409
      ? { leftover_g: Number(s.body.reading_g), method: "model", waste_range_g: null, notes: "saved despite framing warning" }
      : { ...(s.body as Partial<Tray>) };
  }
  const bones = dish.inedible_g, left = Number(base.leftover_g), waste = Math.max(0, left - bones);
  const recordedBones = Number((s?.body as { inedible_g?: number } | undefined)?.inedible_g ?? 0);
  const tray = {
    notes: "", photo_url: null, llm_leftover_g: null, plate_g: null, weighed_g: null, ...base,
    id: nextId++, created_at: new Date().toISOString(), menu_item_id: dish.id, name: dish.name, dish_method: "manual",
    portion_g: dish.portion_g, inedible_g: bones, waste_g: waste, waste_share: waste / dish.portion_g,
    mostly_left: form.get("mostly_left"),
    waste_range_g: base.waste_range_g ? base.waste_range_g.map((v) => Math.max(0, v + recordedBones - bones)) : null,
  } as unknown as Tray;
  trays = [tray, ...trays];
  return reply(tray, 201);
}

/** Answers one app request from the recording and this visit's clicks. */
export async function demoFetch(path: string, init?: RequestInit): Promise<Response> {
  const url = new URL(path, "http://demo"), p = url.pathname, method = init?.method ?? "GET";
  const body = typeof init?.body === "string" ? JSON.parse(init.body) : null;
  const r = await recording();
  if (method === "GET") {
    if (p === "/api/menu") return reply(await menuNow());
    if (p === "/api/trays") return reply(trays);
    if (p === "/api/stats") {
      const stats = (await state()).stats[`${url.searchParams.get("days")}|${url.searchParams.get("stall") ?? ""}`];
      if (!stats) return notHere("This view");
      return reply({ ...stats, suggestions: stats.suggestions.map((s) => ({ ...s, watching: watching.has(s.menu_item_id) })) });
    }
    if (p === "/api/quota") {
      const q = r.get[p] as { per_dish: Record<string, number> }, per_dish = { ...q.per_dish };
      for (const t of trays) per_dish[t.menu_item_id] = (per_dish[t.menu_item_id] ?? 0) + 1;
      return reply({ ...q, per_dish });
    }
    if (p === "/api/scale-check") {
      const weighed = trays.filter((t) => t.weighed_g != null && t.method === "model");
      return reply({ ...(r.get[p] as object), plates: weighed.length, weighed_trays: weighed.length, weighed: weighed.map((t) => ({
        id: t.id, created_at: t.created_at, name: t.name, weighed_g: t.weighed_g, reading_g: t.leftover_g, outlier: false })) });
    }
    if (p in r.get) return reply(r.get[p]);
    return notHere("This");
  }
  if (p === "/api/trays" && method === "POST") return addTray(init!.body as FormData);
  const tray = /^\/api\/trays\/(\d+)(?:\/(\w+))?$/.exec(p);
  if (tray) {
    const t = trays.find((x) => x.id === Number(tray[1]));
    if (!t) return reply({ detail: "no such tray" }, 404);
    if (method === "DELETE") { trays = trays.filter((x) => x !== t); return reply(null, 204); }
    const next = tray[2] === "clean" ? { ...t, leftover_g: 0, waste_g: 0, waste_share: 0, waste_range_g: null, method: "manual" as const }
      : { ...t, weighed_g: body.weighed_g };
    trays = trays.map((x) => (x === t ? next : x));
    return reply(next);
  }
  const item = /^\/api\/menu\/(\d+)$/.exec(p);
  if (item && method === "PATCH" && typeof body.watch === "boolean") {
    if (body.watch) watching.add(Number(item[1])); else watching.delete(Number(item[1]));
    return reply((await menuNow()).find((m) => m.id === Number(item[1])));
  }
  const step = r.steps.find((s) => (item && method === "PATCH" && s.kind === "cut" && s.menu_item_id === Number(item[1]) && s.portion_g === body.portion_g)
    || (p === "/api/menu" && method === "POST" && s.kind === "small_option" && s.menu_item_id === body.small_of && s.portion_g === body.portion_g));
  if (step) {
    applied.add(step.key);
    watching.delete(step.menu_item_id);
    return reply({ ...(await menuNow()).find((m) => m.id === step.menu_item_id), logged_change: true });
  }
  return notHere("This change");
}

/** Sample plates for the scan page: a visitor has no tray return to photograph. */
export function DemoSamples({ samples, onPick }: { samples: Sample[]; onPick: (f: File) => void }) {
  async function choose(s: Sample) {
    const blob = await fetch(BASE + s.file).then((r) => r.blob());
    onPick(new File([blob], s.file, { type: blob.type }));
    sample = s.file;
  }
  return (
    <div className="field">
      <span className="label-text">Sample plates <span className="fine">(with the model's recorded readings)</span></span>
      <div className="demo-samples">
        {samples.map((s) => (
          <button key={s.file} type="button" onClick={() => choose(s)} title={s.credit}>
            <img src={BASE + s.file} alt="" loading="lazy" />{s.label}
          </button>
        ))}
      </div>
      <span className="fine">
        Photos, resized: <a href="https://huggingface.co/datasets/AI-ServicesBB/food-waste-dataset">Food Waste Dataset</a> (AI
        Service Centre Berlin-Brandenburg / HPI) and <a href="https://github.com/google-research-datasets/Nutrition5k">Nutrition5k</a>{" "}
        (Google Research), both <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
      </span>
    </div>
  );
}
export const ownPhoto = () => { sample = null; };
