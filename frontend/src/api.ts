export type Health = {
  ok: boolean; vision_llm: boolean; mass_model: string | null; admin_token_required?: boolean; empty_plate_g?: number | null;
  framing_check?: boolean; framing_source?: "site" | "default" | null; loading?: boolean; grams_factor?: number;
};

/** The site's cumulative scale check (server: ml.scale_check.site_report). */
export type FoodCostInfo = { food_cost_per_kg: number | null; env: number | null; set_in_app: boolean };

export type ScaleCheck = {
  plates: number; min_plates: number; ready: boolean; current_factor: number; model: string | null; weighed_trays: number;
  fitted_on?: "leftover_sized" | "all"; max_g?: number; plates_fitted?: number;
  mae_g?: number; bias_g?: number; factor?: number; interval?: [number, number]; clear_bias?: boolean;
  suggested_factor?: number; mae_g_after?: number; bias_g_after?: number;
  bias_known_to_g?: number; target_g?: number; more_plates_for_target?: number;
  env_factor: number; set_in_app: boolean; applied_at: string | null;
  weighed: { id: number; created_at: string; name: string; weighed_g: number; reading_g: number; outlier: boolean }[];
};

type ProbeRate = { n: number; warned: number };
/** Retraining the framing check on this stand's own photos (server: ml.framing.fit_site). */
export type FramingSetup = {
  available: boolean; source: "site" | "default" | null; photos: number; minimum: number; recommended: number;
  photo_days: number; state: "idle" | "training" | "done" | "error"; message: string; photos_used: number | null;
  retrain_above: number; installed: boolean | null;
  /** Since the current check was set up: model scans, and how many were saved despite a framing warning. */
  in_use: { since: string | null; scans: number; saved_despite_warning: number };
  result: Record<"untouched" | "closer_1.5x" | "further_0.6x" | "tilted_35deg" | "off_centre_25pct", ProbeRate> | null;
};

/** The scan was refused because the photo looks badly framed (server: ml.framing). */
export type FramingProblem = {
  message: string;
  reading_g: number;
  framing: { ok: boolean; problem: "too_close" | "too_far" | "tilted" | "off_centre"; zoom: number; tilt_deg: number; shift: number; advice: string };
};

/** An error from the API, with the parsed response body when there is one. */
export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly body: unknown) {
    super(message);
  }
}

export type MenuItem = { id: number; name: string; stall: string; portion_g: number; inedible_g: number; plates_per_day?: number | null; watch_since?: string | null };

export type Tray = {
  id: number;
  created_at: string;
  menu_item_id: number;
  name: string;
  photo: string | null;
  photo_url: string | null;
  leftover_g: number;
  portion_g: number;
  waste_g: number;
  waste_share: number;
  method: "model" | "vision_llm" | "manual" | "simulated";
  dish_method: string;
  llm_leftover_g: number | null;
  notes: string;
  uncertainty_g?: number | null;
  typical_bias_g?: number | null;
  waste_range_g?: [number, number] | null;
  mostly_left?: LeftoverKind | null;
  looks_clean?: boolean;
  raw_g?: number | null;
  weighed_g?: number | null;
  /** The dish's empty plate weight, as last used when weighing (server-side, shared by every phone). */
  plate_g?: number | null;
};

export type DishStat = {
  menu_item_id: number;
  name: string;
  stall: string;
  portion_g: number;
  trays: number;
  current_trays?: number;
  archived?: boolean;
  waste_g: number;
  avg_waste_g: number;
  waste_share: number;
  share_of_total: number;
};

export type DayStat = {
  date: string; trays: number; waste_g: number; waste_share: number;
  /** The dish of the latest portion change in view (Stats.daily_focus); null on days with too few of its trays. */
  focus_trays: number; focus_waste_share: number | null;
};

export type Suggestion = {
  menu_item_id: number;
  name: string;
  current_portion_g: number;
  suggested_portion_g: number;
  waste_share: number;
  trays: number;
  kind: "cut" | "small_option";
  share_wanting_more: number;
  small_takers_share?: number;
  mostly_left: {
    kind: LeftoverKind; share: number; tagged: number;
    cut_g: number | null; median_left_g: number | null; saving_kg_per_week: number | null;
  } | null;
  projected_saving_kg_per_week: number;
  // across every plate sold, when the menu gives the dish's plates a day
  saving_kg_per_week_all_sold?: number | null;
  // picked for a pilot change: the scan page asks for about 20 a day of it
  watching?: boolean;
  bias_allowance_g?: number;
  alternatives?: Suggestion[];
};

export type LeftoverKind = "rice" | "noodles" | "vegetables" | "meat" | "sides";
export const LEFTOVER_LABEL: Record<LeftoverKind, string> = {
  rice: "Rice", noodles: "Noodles", vegetables: "Vegetables", meat: "Meat or fish", sides: "Sides or sauce",
};

export type PortionChange = {
  menu_item_id: number;
  name: string;
  changed_at: string;
  old_g: number;
  new_g: number;
  kind?: "portion" | "small_option";
  before_avg_waste_g: number | null;
  after_avg_waste_g: number | null;
  trays_before: number;
  trays_after: number;
  days_after?: number;
  comparison_before_avg_waste_g: number | null;
  comparison_after_avg_waste_g: number | null;
  net_change_share: number | null;
  net_change_interval?: [number, number] | null;
};

export type HeldBack = { menu_item_id: number; name: string; cut_g: number; bias_allowance_g: number; reason?: "small" | "bias" | "margin" };

export type Stats = {
  window: { days: number; since: string; until: string; days_with_data?: number };
  totals: {
    trays: number; waste_kg: number; waste_share: number; avg_waste_g: number;
    per_year_kg: number | null; suggested_saving_kg_per_year: number; co2e_per_kg: number; food_cost_per_kg?: number | null;
    suggested_saving_kg_per_year_all_sold?: number | null; suggestions_with_plates_sold?: number;
  };
  by_dish: DishStat[];
  daily: DayStat[];
  weekday_notes?: { menu_item_id: number; name: string; day: string; excess: number; day_avg_g: number; other_avg_g: number; trays: number }[];
  daily_focus?: { menu_item_id: number; name: string; changed_at: string; before_share: number | null; after_share: number | null } | null;
  suggestions: Suggestion[];
  held_back?: HeldBack[];
  portion_changes: PortionChange[];
  methods: Record<string, number>;
  real_only?: boolean;
  stall?: string | null;
  min_trays?: number;
};

const TOKEN_KEY = "scrapscale-admin-token";
const SCAN_KEY = "scrapscale-scan-key";

// A mounted phone is set up once by opening #/capture?key=<PLATE_SCAN_TOKEN>: keep the key, drop it from the URL.
{
  const m = window.location.hash.match(/[?&]key=([^&]+)/);
  if (m) {
    localStorage.setItem(SCAN_KEY, decodeURIComponent(m[1]));
    window.history.replaceState(null, "", window.location.hash.replace(/[?&]key=[^&]+/, ""));
  }
}

/** The web demo on GitHub Pages has no server: src/demo.tsx answers with recorded responses. */
export const DEMO = import.meta.env.VITE_DEMO === "1";

async function authedFetch(path: string, init?: RequestInit): Promise<Response> {
  if (DEMO) return (await import("./demo")).demoFetch(path, init);
  const headers = new Headers(init?.headers);
  const token = localStorage.getItem(TOKEN_KEY);
  if (token) headers.set("X-Admin-Token", token);
  const scanKey = localStorage.getItem(SCAN_KEY);
  if (scanKey) headers.set("X-Scan-Token", scanKey);
  return fetch(path, { ...init, headers });
}

async function request<T>(path: string, init?: RequestInit, retried = false): Promise<T> {
  const res = await authedFetch(path, init);
  const scanRefused = res.status === 401 && (await res.clone().json().catch(() => ({}))).detail === "scan key required";
  if (res.status === 401 && !retried) {
    // The server can protect scanning (scan key) and editing (admin token): ask once, remember it.
    const entered = window.prompt(scanRefused
      ? "Scan key for this canteen (asked once, kept on this device):"
      : "Admin token for this canteen (asked once, kept on this device):");
    if (entered) {
      localStorage.setItem(scanRefused ? SCAN_KEY : TOKEN_KEY, entered.trim());
      return request<T>(path, init, true);
    }
  }
  if (res.status === 401) localStorage.removeItem(scanRefused ? SCAN_KEY : TOKEN_KEY);
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    let body: { detail?: unknown } | null = null;
    try {
      body = await res.json();
      const d = body?.detail;
      if (typeof d === "string") detail = d;
      else if (Array.isArray(d)) detail = d.map((x: { msg: string }) => x.msg).join("; ");
      else if (d && typeof d === "object" && "message" in d) detail = String((d as { message: unknown }).message);
    } catch {
      /* not JSON */
    }
    throw new ApiError(detail, res.status, body?.detail ?? null);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => request<Health>("/api/health"),
  menu: () => request<MenuItem[]>("/api/menu"),
  addMenu: (item: Omit<MenuItem, "id">) => request<MenuItem>("/api/menu", json("POST", item)),
  updateMenu: (id: number, patch: Partial<Pick<MenuItem, "portion_g" | "inedible_g" | "plates_per_day">> & { correction?: boolean; watch?: boolean }) =>
    request<MenuItem & { logged_change?: boolean }>(`/api/menu/${id}`, json("PATCH", patch)),
  archiveMenu: (id: number) => request<void>(`/api/menu/${id}`, { method: "DELETE" }),
  addSmallOption: async (id: number, portion: number) => {
    const all = await request<MenuItem[]>("/api/menu");
    const base = all.find((m) => m.id === id);
    if (!base) throw new Error("dish not found");
    return request<MenuItem>("/api/menu", json("POST", {
      name: `${base.name} (small)`, stall: base.stall, portion_g: portion, inedible_g: base.inedible_g, small_of: id,
    }));
  },
  stats: (days: number, realOnly = false, stall = "") =>
    request<Stats>(`/api/stats?days=${days}&real_only=${realOnly}${stall ? `&stall=${encodeURIComponent(stall)}` : ""}`),
  stalls: () => request<string[]>("/api/stalls"),
  /** Download every real tray as CSV (sends the admin token, so it can't be a plain link). */
  exportCsv: async () => {
    const res = await authedFetch("/api/export/trays.csv");
    if (!res.ok) throw new Error(res.status === 401 ? "the admin token is needed to export" : `${res.status} ${res.statusText}`);
    const url = URL.createObjectURL(await res.blob());
    const a = Object.assign(document.createElement("a"), {
      href: url, download: /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") ?? "")?.[1] ?? "scrapscale-trays.csv",
    });
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
  quota: () => request<{
    per_dish: Record<string, number>; needed_per_week: number;
    daily_target_today?: Record<string, number>; needed_per_day?: number;
  }>("/api/quota"),
  trays: (limit = 50) => request<Tray[]>(`/api/trays?limit=${limit}`),
  deleteTray: (id: number) => request<void>(`/api/trays/${id}`, { method: "DELETE" }),
  markClean: (id: number) => request<Tray>(`/api/trays/${id}/clean`, { method: "POST" }),
  setWeighed: (id: number, weighed_g: number | null, plate_g?: number) => request<Tray>(`/api/trays/${id}/weighed`, json("PUT", { weighed_g, plate_g })),
  scaleCheck: () => request<ScaleCheck>("/api/scale-check"),
  applyScale: (reset: boolean, factor?: number) => request<ScaleCheck>("/api/scale-check/apply", json("POST", { reset, factor })),
  foodCost: () => request<FoodCostInfo>("/api/food-cost"),
  setFoodCost: (v: number | null) => request<FoodCostInfo>("/api/food-cost", json("PUT", { food_cost_per_kg: v })),
  framingSetup: () => request<FramingSetup>("/api/framing-setup"),
  startFramingSetup: () => request<FramingSetup>("/api/framing-setup", { method: "POST" }),
  resetFramingSetup: () => request<FramingSetup>("/api/framing-setup/reset", { method: "POST" }),
  undoTray: (id: number) => request<void>(`/api/trays/${id}/recent`, { method: "DELETE" }),
  addTray: (photo: Blob | null, opts: { menuItemId?: number; leftoverFraction?: number; mostlyLeft?: LeftoverKind; ignoreFraming?: boolean }) => {
    const form = new FormData();
    if (photo) form.append("photo", photo, "tray.jpg");
    if (opts.menuItemId != null) form.append("menu_item_id", String(opts.menuItemId));
    if (opts.leftoverFraction != null) form.append("leftover_fraction", String(opts.leftoverFraction));
    if (opts.mostlyLeft != null) form.append("mostly_left", opts.mostlyLeft);
    if (opts.ignoreFraming) form.append("ignore_framing", "true");
    // Weak canteen Wi-Fi: give up after 45 s with a clear message instead of "Analysing…" forever.
    return request<Tray>("/api/trays", { method: "POST", body: form, signal: AbortSignal.timeout(45000) })
      .catch((e: Error) => {
        if (e.name === "TimeoutError") throw new Error("No answer from the server in 45 s. Check the Wi-Fi and tap Analyse again.");
        throw e;
      });
  },
};

export const fmt = {
  kg: (kg: number) => (kg >= 100 ? kg.toFixed(0) : kg.toFixed(1)),
  g: (g: number) => Math.round(g).toLocaleString("en-SG"),
  pct: (x: number) => `${Math.round(x * 100)}%`,
  int: (n: number) => n.toLocaleString("en-SG"),
  // A bare date ("2026-12-08") is read as local midnight; new Date() would take it as UTC and show the
  // previous day west of Greenwich.
  date: (iso: string) => new Date(iso.length === 10 ? iso + "T00:00:00" : iso).toLocaleDateString("en-SG", { day: "numeric", month: "short" }),
  time: (iso: string) =>
    new Date(iso).toLocaleString("en-SG", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }),
};

export const METHOD_LABEL: Record<Tray["method"], string> = {
  model: "Our model",
  vision_llm: "Vision AI",
  manual: "Entered by hand",
  simulated: "Simulated",
};
