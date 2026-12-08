export type Health = { ok: boolean; vision_llm: boolean; mass_model: string | null; admin_token_required?: boolean; empty_plate_g?: number | null };

export type MenuItem = { id: number; name: string; stall: string; portion_g: number; inedible_g: number };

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
  mostly_left?: LeftoverKind | null;
  looks_clean?: boolean;
};

export type DishStat = {
  menu_item_id: number;
  name: string;
  stall: string;
  portion_g: number;
  trays: number;
  waste_g: number;
  avg_waste_g: number;
  waste_share: number;
  share_of_total: number;
};

export type DayStat = { date: string; trays: number; waste_g: number; waste_share: number };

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

export type HeldBack = { menu_item_id: number; name: string; cut_g: number; bias_allowance_g: number };

export type Stats = {
  window: { days: number; since: string; until: string };
  totals: {
    trays: number; waste_kg: number; waste_share: number; avg_waste_g: number;
    per_year_kg: number; suggested_saving_kg_per_year: number; co2e_per_kg: number; food_cost_per_kg?: number | null;
  };
  by_dish: DishStat[];
  daily: DayStat[];
  suggestions: Suggestion[];
  held_back?: HeldBack[];
  portion_changes: PortionChange[];
  methods: Record<string, number>;
  real_only?: boolean;
};

const TOKEN_KEY = "platewise-admin-token";
const SCAN_KEY = "platewise-scan-key";

// A mounted phone is set up once by opening #/capture?key=<PLATE_SCAN_TOKEN>: keep the key, drop it from the URL.
{
  const m = window.location.hash.match(/[?&]key=([^&]+)/);
  if (m) {
    localStorage.setItem(SCAN_KEY, decodeURIComponent(m[1]));
    window.history.replaceState(null, "", window.location.hash.replace(/[?&]key=[^&]+/, ""));
  }
}

async function request<T>(path: string, init?: RequestInit, retried = false): Promise<T> {
  const headers = new Headers(init?.headers);
  const token = localStorage.getItem(TOKEN_KEY);
  if (token) headers.set("X-Admin-Token", token);
  const scanKey = localStorage.getItem(SCAN_KEY);
  if (scanKey) headers.set("X-Scan-Token", scanKey);
  const res = await fetch(path, { ...init, headers });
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
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* not JSON */
    }
    throw new Error(detail);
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
  updateMenu: (id: number, patch: Partial<Pick<MenuItem, "portion_g" | "inedible_g">> & { correction?: boolean }) =>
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
  stats: (days: number, realOnly = false) => request<Stats>(`/api/stats?days=${days}&real_only=${realOnly}`),
  quota: () => request<{ per_dish: Record<string, number>; needed_per_week: number }>("/api/quota"),
  trays: (limit = 50) => request<Tray[]>(`/api/trays?limit=${limit}`),
  deleteTray: (id: number) => request<void>(`/api/trays/${id}`, { method: "DELETE" }),
  markClean: (id: number) => request<Tray>(`/api/trays/${id}/clean`, { method: "POST" }),
  addTray: (photo: Blob | null, opts: { menuItemId?: number; leftoverFraction?: number; mostlyLeft?: LeftoverKind }) => {
    const form = new FormData();
    if (photo) form.append("photo", photo, "tray.jpg");
    if (opts.menuItemId != null) form.append("menu_item_id", String(opts.menuItemId));
    if (opts.leftoverFraction != null) form.append("leftover_fraction", String(opts.leftoverFraction));
    if (opts.mostlyLeft != null) form.append("mostly_left", opts.mostlyLeft);
    return request<Tray>("/api/trays", { method: "POST", body: form });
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
