export type Health = { ok: boolean; vision_llm: boolean; mass_model: string | null; admin_token_required?: boolean };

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
  share_wanting_more: number;
  projected_saving_kg_per_week: number;
};

export type PortionChange = {
  menu_item_id: number;
  name: string;
  changed_at: string;
  old_g: number;
  new_g: number;
  before_avg_waste_g: number | null;
  after_avg_waste_g: number | null;
  trays_before: number;
  trays_after: number;
  comparison_before_avg_waste_g: number | null;
  comparison_after_avg_waste_g: number | null;
  net_change_share: number | null;
};

export type Stats = {
  window: { days: number; since: string; until: string };
  totals: { trays: number; waste_kg: number; waste_share: number; avg_waste_g: number };
  by_dish: DishStat[];
  daily: DayStat[];
  suggestions: Suggestion[];
  portion_changes: PortionChange[];
  methods: Record<string, number>;
};

const TOKEN_KEY = "platewise-admin-token";

async function request<T>(path: string, init?: RequestInit, retried = false): Promise<T> {
  const headers = new Headers(init?.headers);
  const token = localStorage.getItem(TOKEN_KEY);
  if (token) headers.set("X-Admin-Token", token);
  const res = await fetch(path, { ...init, headers });
  if (res.status === 401 && !retried) {
    // The server protects menu edits and deletions with an admin token: ask once, remember it.
    const entered = window.prompt("Admin token for this canteen (asked once, kept on this device):");
    if (entered) {
      localStorage.setItem(TOKEN_KEY, entered.trim());
      return request<T>(path, init, true);
    }
  }
  if (res.status === 401) localStorage.removeItem(TOKEN_KEY);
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
  updateMenu: (id: number, patch: Partial<Pick<MenuItem, "portion_g" | "inedible_g">>) =>
    request<MenuItem>(`/api/menu/${id}`, json("PATCH", patch)),
  stats: (days: number) => request<Stats>(`/api/stats?days=${days}`),
  trays: (limit = 50) => request<Tray[]>(`/api/trays?limit=${limit}`),
  deleteTray: (id: number) => request<void>(`/api/trays/${id}`, { method: "DELETE" }),
  addTray: (photo: Blob, opts: { menuItemId?: number; leftoverFraction?: number }) => {
    const form = new FormData();
    form.append("photo", photo, "tray.jpg");
    if (opts.menuItemId != null) form.append("menu_item_id", String(opts.menuItemId));
    if (opts.leftoverFraction != null) form.append("leftover_fraction", String(opts.leftoverFraction));
    return request<Tray>("/api/trays", { method: "POST", body: form });
  },
};

export const fmt = {
  kg: (kg: number) => (kg >= 100 ? kg.toFixed(0) : kg.toFixed(1)),
  g: (g: number) => Math.round(g).toLocaleString("en-SG"),
  pct: (x: number) => `${Math.round(x * 100)}%`,
  int: (n: number) => n.toLocaleString("en-SG"),
  date: (iso: string) => new Date(iso).toLocaleDateString("en-SG", { day: "numeric", month: "short" }),
  time: (iso: string) =>
    new Date(iso).toLocaleString("en-SG", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }),
};

export const METHOD_LABEL: Record<Tray["method"], string> = {
  model: "Our model",
  vision_llm: "Vision AI",
  manual: "Entered by hand",
  simulated: "Simulated",
};
