import { useCallback, useEffect, useState } from "react";
import {
  Area, Bar, BarChart, CartesianGrid, ComposedChart, LabelList, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis,
  YAxis,
} from "recharts";
import { api, fmt, LEFTOVER_LABEL, type DayStat, type DishStat, type HeldBack, type Stats, type Suggestion } from "../api";
import { InfoIcon } from "../icons";

const RANGES = [7, 14, 28] as const;

export default function Dashboard() {
  const [days, setDays] = useState<number>(28);
  const [realOnly, setRealOnly] = useState(false);
  const [stall, setStall] = useState("");
  const [stalls, setStalls] = useState<string[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    setError(null);
    api.stats(days, realOnly, stall).then(setStats).catch((e) => setError(String(e.message ?? e)));
  }, [days, realOnly, stall]);
  useEffect(load, [load]);
  useEffect(() => { api.stalls().then(setStalls).catch(() => {}); }, []);

  if (error)
    return (
      <div className="banner error" role="alert">
        <span>{error}</span>
        <button className="btn small" onClick={load}>Try again</button>
      </div>
    );
  if (!stats) return <p className="sub">Loading…</p>;

  const simulated = stats.methods.simulated ?? 0;
  const real = Object.entries(stats.methods).reduce((n, [m, k]) => n + (m === "simulated" ? 0 : k), 0);
  const { totals } = stats;

  return (
    <div className="stack">
      <div className="row">
        <div>
          <h1>Plate waste</h1>
          <p className="sub" style={{ margin: 0 }}>
            Food left on returned trays, {fmt.date(stats.window.since)} – {fmt.date(addDays(stats.window.until, -1))}
          </p>
          {/* one quiet line, not a banner: still says plainly that these trays are simulated, not measured */}
          {simulated > 0 && !realOnly && (
            <p className="fine" role="note" style={{ margin: "4px 0 0" }}>
              Sample data: {simulated === totals.trays ? "all" : `${fmt.int(simulated)} of the`} {fmt.int(totals.trays)} trays
              here are simulated, not measured.
              {real > 0 && <> <button className="linkbtn" style={{ fontSize: 13 }} onClick={() => setRealOnly(true)}>Show real trays only</button></>}
            </p>
          )}
          {realOnly && (
            <p className="fine" role="note" style={{ margin: "4px 0 0" }}>
              Real trays only ({fmt.int(simulated)} simulated hidden).{" "}
              <button className="linkbtn" style={{ fontSize: 13 }} onClick={() => setRealOnly(false)}>Show all</button>
            </p>
          )}
        </div>
        <div className="spacer" />
        {stalls.length > 1 && (
          <select className="select" aria-label="Stall" value={stall} onChange={(e) => setStall(e.target.value)}>
            <option value="">All stalls</option>
            {stalls.map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        )}
        <div className="seg" role="group" aria-label="Time range">
          {RANGES.map((d) => (
            <button key={d} aria-pressed={days === d} onClick={() => setDays(d)}>
              {d} days
            </button>
          ))}
        </div>
      </div>

      {totals.trays === 0 ? (
        <div className="card empty">
          No trays in this period yet. <a href="#/capture">Scan the first tray</a>.
        </div>
      ) : (
        <>
          <section className="grid cols-hero" aria-label="Totals">
            <div className="card tile hero">
              <div className="label">Avoidable food waste on scanned trays</div>
              <div className="value">
                {fmt.kg(totals.waste_kg)}<span className="unit">kg</span>
              </div>
              <div className="note">bones and shells excluded</div>
              {totals.per_year_kg != null ? (
                <div className="note" title={`Scanned trays only, scaled to 365 days. CO2e: ${totals.co2e_per_kg.toFixed(1)} kg per kg of food wasted, from Qian et al. (2022).`}>
                  ≈ {fmt.kg(totals.per_year_kg / 1000)} t a year binned at this rate · ≈ {fmt.kg((totals.per_year_kg * totals.co2e_per_kg) / 1000)} t CO₂e
                </div>
              ) : (
                <div className="note">A yearly estimate appears after a week of scans.</div>
              )}
            </div>
            <Tile label="Trays scanned" value={fmt.int(totals.trays)} />
            <Tile label="Waste per tray" value={fmt.g(totals.avg_waste_g)} unit="g" />
            <Tile label="Share of food served" value={fmt.pct(totals.waste_share)} note="that came back uneaten" />
          </section>

          <section className="grid cols-2">
            <div className="stack">
              <div className="card">
                <h2>Where the waste comes from</h2>
                <p className="card-sub">Avoidable waste by dish, kg</p>
                <WithTable table={<DishTable rows={stats.by_dish} />}>
                  <DishChart rows={stats.by_dish} />
                </WithTable>
                <WeekdayNotes notes={stats.weekday_notes ?? []} />
              </div>
              <Impact stats={stats} />
            </div>
            <Suggestions items={stats.suggestions} held={stats.held_back ?? []} onApplied={load} totals={totals}
              dishes={stats.by_dish} minTrays={stats.min_trays ?? 30} />
          </section>

          <section className="card">
            <h2>Daily waste rate</h2>
            <p className="card-sub">Share of food served that came back uneaten, per day (today joins once it is over)</p>
            <WithTable table={<DayTable rows={stats.daily} focus={focusName(stats)} />}>
              <DailyChart rows={stats.daily} focus={focusName(stats)} focusInfo={stats.daily_focus ?? null}
                changes={stats.portion_changes.map((c) => c.changed_at.slice(0, 10))} />
            </WithTable>
          </section>
        </>
      )}
    </div>
  );
}

function addDays(iso: string, n: number) {
  const d = new Date(iso);
  d.setDate(d.getDate() + n);
  return d.toISOString();
}

function Tile({ label, value, unit, note }: { label: string; value: string; unit?: string; note?: string }) {
  return (
    <div className="card tile">
      <div className="label">{label}</div>
      <div className="value">
        {value}
        {unit && <span className="unit">{unit}</span>}
      </div>
      {note && <div className="note">{note}</div>}
    </div>
  );
}

function WithTable({ children, table }: { children: React.ReactNode; table: React.ReactNode }) {
  const [showTable, setShowTable] = useState(false);
  return (
    <>
      {showTable ? table : children}
      <div style={{ marginTop: 8 }}>
        <button className="linkbtn" onClick={() => setShowTable((s) => !s)}>
          {showTable ? "Show chart" : "Show as table"}
        </button>
      </div>
    </>
  );
}

// ------------------------------------------------------------------ charts

function Tip({ value, label, extra }: { value: string; label: string; extra?: string }) {
  return (
    <div className="chart-tip">
      <div className="v">{value}</div>
      <div className="k">{label}</div>
      {extra && <div className="k">{extra}</div>}
    </div>
  );
}

function DishChart({ rows }: { rows: DishStat[] }) {
  const data = rows.map((r) => ({ ...r, kg: r.waste_g / 1000 }));
  const height = Math.max(220, data.length * 34 + 30);
  return (
    <div style={{ width: "100%", height }} role="img" aria-label="Avoidable waste by dish in kilograms">
      <ResponsiveContainer>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 48, bottom: 0, left: 0 }} barCategoryGap={8}>
          <CartesianGrid horizontal={false} stroke="var(--grid)" />
          <XAxis type="number" tickLine={false} axisLine={{ stroke: "var(--axis)" }} />
          <YAxis type="category" dataKey="name" width={130} tickLine={false} axisLine={{ stroke: "var(--axis)" }} interval={0}
            tickFormatter={(n: string) => n.replace(/\s*\((?!small\)).*\)$/, "")} />
          <Tooltip
            cursor={{ fill: "var(--surface-2)" }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const d = payload[0].payload as DishStat & { kg: number };
              return (
                <Tip
                  value={`${d.kg.toFixed(1)} kg`}
                  label={d.name}
                  extra={`${fmt.int(d.trays)} trays · ${fmt.g(d.avg_waste_g)} g each · ${fmt.pct(d.waste_share)} of serving`}
                />
              );
            }}
          />
          <Bar dataKey="kg" fill="var(--series-1)" radius={[0, 4, 4, 0]} maxBarSize={22} isAnimationActive={false}>
            <LabelList dataKey="kg" position="right" formatter={(v: number) => v.toFixed(1)} style={{ fill: "var(--ink-2)", fontSize: 12 }} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

/** The dish of the latest portion change, when it has days with enough trays to plot on its own. */
function focusName(stats: Stats): string | null {
  return stats.daily_focus && stats.daily.some((d) => d.focus_waste_share != null) ? stats.daily_focus.name : null;
}

function DailyChart({ rows, changes, focus, focusInfo }: {
  rows: DayStat[]; changes: string[]; focus: string | null; focusInfo: Stats["daily_focus"] | null;
}) {
  // today is left out until it is over: a few morning trays would draw a false plunge or spike
  const today = new Date().toLocaleDateString("sv");  // local YYYY-MM-DD
  const full = rows.filter((r) => r.date !== today);
  const data = (full.length ? full : rows).map((r) => ({
    ...r, pct: r.waste_share * 100, focusPct: r.focus_waste_share == null ? null : r.focus_waste_share * 100,
  }));
  const dates = new Set(data.map((d) => d.date));
  // the changed dish's average before and after, as dashed steps: the same comparison as "Did it work?"
  const at = focusInfo?.changed_at.slice(0, 10);
  const steps = focus && at && dates.has(at) && data.length ? [
    focusInfo!.before_share != null && data[0].date < at ? [data[0].date, at, focusInfo!.before_share * 100] : null,
    focusInfo!.after_share != null && at < data[data.length - 1].date ? [at, data[data.length - 1].date, focusInfo!.after_share * 100] : null,
  ].filter((x): x is [string, string, number] => x != null) : [];
  return (
    <>
    {focus && (
      <div className="legend" aria-hidden="true">
        <span className="key"><span className="swatch" style={{ background: "var(--series-1)" }} />All dishes</span>
        <span className="key"><span className="swatch" style={{ background: "var(--series-2)" }} />{focus} (the dish that changed)</span>
        {steps.length > 0 && (
          <span className="key"><span className="swatch dashed" style={{ borderColor: "var(--series-2)" }} />its average before and after</span>
        )}
      </div>
    )}
    <div style={{ width: "100%", height: 260 }} role="img"
      aria-label={`Daily share of food served that was wasted${focus ? `, all dishes and ${focus} alone` : ""}`}>
      <ResponsiveContainer>
        <ComposedChart data={data} margin={{ top: 16, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--grid)" />
          <XAxis dataKey="date" tickFormatter={fmt.date} tickLine={false} axisLine={{ stroke: "var(--axis)" }} minTickGap={24} />
          <YAxis tickFormatter={(v) => `${v}%`} tickLine={false} axisLine={false} width={44} domain={[0, "auto"]} allowDecimals={false} />
          <Tooltip
            cursor={{ stroke: "var(--axis)", strokeWidth: 1 }}
            content={({ active, payload }) => {
              if (!active || !payload?.length) return null;
              const d = payload[0].payload as DayStat & { pct: number; focusPct: number | null };
              return <Tip value={`${d.pct.toFixed(1)}%`} label={`${fmt.date(d.date)}${focus ? " · all dishes" : ""}`}
                extra={`${fmt.int(d.trays)} trays · ${(d.waste_g / 1000).toFixed(1)} kg` +
                  (focus && d.focusPct != null ? ` · ${focus}: ${d.focusPct.toFixed(1)}% (${d.focus_trays} trays)` : "")} />;
            }}
          />
          {changes.filter((c) => dates.has(c)).map((c) => (
            <ReferenceLine key={c} x={c} stroke="var(--ink-2)" strokeWidth={1}
              label={{ value: "Portion change", fill: "var(--ink-2)", fontSize: 12,
                // a change on the last day sits on the right edge: put its label inside, or it is cut off
                position: c === data[data.length - 1]?.date ? "insideTopRight" : "top" }} />
          ))}
          <Area
            type="monotone" dataKey="pct" stroke="var(--series-1)" strokeWidth={2} fill="var(--series-1-wash)" fillOpacity={1}
            activeDot={{ r: 5, stroke: "var(--surface)", strokeWidth: 2, fill: "var(--series-1)" }} dot={false} isAnimationActive={false}
          />
          {steps.map(([x1, x2, y]) => (
            <ReferenceLine key={x1} segment={[{ x: x1, y }, { x: x2, y }]} stroke="var(--series-2)" strokeWidth={2}
              strokeDasharray="6 4" ifOverflow="extendDomain" />
          ))}
          {focus && (
            <Line type="monotone" dataKey="focusPct" stroke="var(--series-2)" strokeWidth={2} dot={false} connectNulls={false}
              activeDot={{ r: 5, stroke: "var(--surface)", strokeWidth: 2, fill: "var(--series-2)" }} isAnimationActive={false} />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
    </>
  );
}

/** Dishes that come back clearly more on one weekday (server: stats.weekday_notes): cook less that day. */
function WeekdayNotes({ notes }: { notes: NonNullable<Stats["weekday_notes"]> }) {
  if (!notes.length) {
    return <p className="fine" style={{ marginTop: 12 }}>No dish comes back clearly more on one day of the week.</p>;
  }
  return (
    <div className="stack" style={{ gap: 6, marginTop: 14 }}>
      <strong style={{ fontSize: 15 }}>By day of the week</strong>
      {notes.slice(0, 4).map((n) => (
        <div key={n.menu_item_id} className="why">
          <strong>{n.name}</strong>: {Math.round(n.excess * 100)}% more left on {n.day}s ({fmt.g(n.day_avg_g)} g vs{" "}
          {fmt.g(n.other_avg_g)} g a tray, from {n.trays} trays). Cook a little less that day.
        </div>
      ))}
    </div>
  );
}

function DishTable({ rows }: { rows: DishStat[] }) {
  return (
    <table>
      <thead>
        <tr><th>Dish</th><th className="num">Trays</th><th className="num">Waste, kg</th><th className="num">Per tray, g</th><th className="num">Of serving</th></tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.menu_item_id}>
            <td>{r.name}</td>
            <td className="num">{fmt.int(r.trays)}</td>
            <td className="num">{(r.waste_g / 1000).toFixed(1)}</td>
            <td className="num">{fmt.g(r.avg_waste_g)}</td>
            <td className="num">{fmt.pct(r.waste_share)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function DayTable({ rows, focus }: { rows: DayStat[]; focus: string | null }) {
  return (
    <div style={{ maxHeight: 260, overflowY: "auto" }}>
      <table>
        <thead><tr><th>Date</th><th className="num">Trays</th><th className="num">Waste, kg</th><th className="num">Waste rate</th>{focus && <th className="num">{focus}</th>}</tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.date}>
              <td>{fmt.date(r.date)}</td>
              <td className="num">{fmt.int(r.trays)}</td>
              <td className="num">{(r.waste_g / 1000).toFixed(1)}</td>
              <td className="num">{(r.waste_share * 100).toFixed(1)}%</td>
              {focus && <td className="num">{r.focus_waste_share == null ? "–" : `${(r.focus_waste_share * 100).toFixed(1)}%`}</td>}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ------------------------------------------------------------------ actions

function Suggestions({ items, held, onApplied, totals, dishes, minTrays }: {
  items: Suggestion[]; held: HeldBack[]; onApplied: () => void; totals: Stats["totals"]; dishes: DishStat[]; minTrays: number;
}) {
  // Dishes that don't have enough trays at today's serving for advice yet: say so, or an empty card
  // looks like a broken feature in a new canteen's first weeks.
  const waiting = dishes.filter((d) => !d.archived && (d.current_trays ?? d.trays) < minTrays);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const keyOf = (s: Suggestion) => `${s.menu_item_id}-${s.kind}`;

  async function watch(s: Suggestion) {
    setBusy(`${keyOf(s)}-watch`);
    try {
      await api.updateMenu(s.menu_item_id, { watch: !s.watching });
      onApplied();
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setBusy(null);
    }
  }

  async function apply(s: Suggestion) {
    if (s.kind === "cut") {
      const more = Math.round(s.share_wanting_more * 100);
      if (!confirm(`Change the ${s.name} serving from ${s.current_portion_g} g to ${s.suggested_portion_g} g?

` +
        `About ${more}% of diners ate more than that, so offer a free top-up on request.`)) return;
    } else if (!confirm(`Add "${s.name} (small)" at ${s.suggested_portion_g} g to the menu, next to the ` +
      `${s.current_portion_g} g serving?`)) return;
    setBusy(keyOf(s));
    try {
      if (s.kind === "cut") await api.updateMenu(s.menu_item_id, { portion_g: s.suggested_portion_g });
      else await api.addSmallOption(s.menu_item_id, s.suggested_portion_g);
      onApplied();
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="card">
      <h2>Suggested portion changes</h2>
      <p className="card-sub">
        Where at least 15% of the serving routinely comes back. Savings count only food that would have been
        thrown away.
      </p>
      {items.length > 0 && (
        <p className="why" style={{ marginTop: -8 }}>
          All of these together: about <strong>{fmt.int(Math.round(totals.suggested_saving_kg_per_year))} kg</strong> less food
          waste a year (≈ {fmt.int(Math.round(totals.suggested_saving_kg_per_year * totals.co2e_per_kg))} kg CO₂e
          {totals.food_cost_per_kg ? (
            <>, ≈ <strong>{money(totals.suggested_saving_kg_per_year * totals.food_cost_per_kg)}</strong> of ingredients
              at {money(totals.food_cost_per_kg)}/kg</>
          ) : null}) <strong>on the trays scanned</strong>, at this rate.{" "}
          {totals.suggested_saving_kg_per_year_all_sold ? (
            <>Across every plate sold: about <strong>{fmt.int(Math.round(totals.suggested_saving_kg_per_year_all_sold))} kg</strong> a
              year{totals.food_cost_per_kg ? (
                <>, ≈ <strong>{money(totals.suggested_saving_kg_per_year_all_sold * totals.food_cost_per_kg)}</strong></>
              ) : null}
              {(totals.suggestions_with_plates_sold ?? 0) < items.length && (
                <> ({totals.suggestions_with_plates_sold} of {items.length} dishes have plates a day on the{" "}
                  <a href="#/menu">menu</a>; the rest count scanned trays only, and the cards stay ranked by scanned trays
                  until every suggested dish has one)</>
              )}, if the scanned trays are typical: in each scanning slot, scan every tray, finished plates too.</>
          ) : (
            <>Staff scan a sample, so across every plate sold the saving is larger: add each dish's plates
              sold a day on the <a href="#/menu">menu</a> to see it.</>
          )}
        </p>
      )}
      {error && <div className="banner error">{error}</div>}
      {items.length === 0 ? (
        <div className="row" style={{ color: "var(--ink-2)", fontSize: 14 }}>
          <InfoIcon />
          <span>
            Nothing to change right now.
            {waiting.length > 0 && (
              <> Advice needs {minTrays} trays of a dish at its current serving:{" "}
                {waiting.slice(0, 6).map((d) => `${d.name} ${d.current_trays ?? d.trays}/${minTrays}`).join(", ")}
                {waiting.length > 6 ? ", …" : ""}.</>
            )}
          </span>
        </div>
      ) : (
        items.map((s) => (
          <div className="suggestion" key={keyOf(s)}>
            <div>
              <SuggestionText s={s} cost={totals.food_cost_per_kg} />
              {s.mostly_left && (s.kind === "cut" || s.mostly_left.cut_g == null) && (
                <PartAdvice m={s.mostly_left}
                  servingCutG={s.kind === "cut" ? s.current_portion_g - s.suggested_portion_g : undefined} />
              )}
              {s.mostly_left && s.kind !== "cut" && s.mostly_left.cut_g != null && (
                // a different action from the card's own: offered as an alternative, like the other options
                <details className="alt">
                  <summary>
                    Or instead: {s.mostly_left.kind === "sides" ? "a smaller side" : `less ${LEFTOVER_LABEL[s.mostly_left.kind].toLowerCase()}`}
                    {s.mostly_left.saving_kg_per_week != null && ` (saves at least ${s.mostly_left.saving_kg_per_week.toFixed(1)} kg a week)`}
                  </summary>
                  <PartAdvice m={s.mostly_left} />
                </details>
              )}
              {(s.alternatives ?? []).map((alt) => (
                <details key={keyOf(alt)} className="alt">
                  <summary>
                    Or instead:{" "}
                    {alt.kind === "cut"
                      ? `cut to ${alt.suggested_portion_g} g`
                      : `add a ${alt.suggested_portion_g} g small serving`}{" "}
                    (saves about {alt.projected_saving_kg_per_week.toFixed(1)} kg a week)
                  </summary>
                  <div className="row" style={{ marginTop: 6 }}>
                    <SuggestionText s={alt} cost={totals.food_cost_per_kg} />
                    <button className="btn small" onClick={() => apply(alt)} disabled={busy === keyOf(alt)}>
                      {alt.kind === "cut" ? "Apply" : "Add"}
                    </button>
                  </div>
                </details>
              ))}
            </div>
            <div className="stack" style={{ gap: 6, alignItems: "stretch" }}>
              <button className="btn small" onClick={() => apply(s)} disabled={busy === keyOf(s)}>
                {s.kind === "cut" ? "Apply" : "Add"}
              </button>
              <button className={s.watching ? "btn small primary" : "btn small"} onClick={() => watch(s)}
                disabled={busy === `${keyOf(s)}-watch`} aria-pressed={!!s.watching}
                title="For a pilot: measure this dish more closely before changing it (the scan page asks for about 20 a day)">
                {s.watching ? "Watching ✓" : "Watch first"}
              </button>
            </div>
          </div>
        ))
      )}
      {held.length > 0 && (
        <p className="why" style={{ marginTop: 8 }}>
          Not suggested yet:{" "}
          {held.map((h, i) => (
            <span key={h.menu_item_id}>
              {i > 0 && "; "}
              {h.reason === "small" ? (
                <>{h.name} (only a {fmt.g(h.cut_g)} g cut: too small to be worth changing the serving)</>
              ) : h.reason === "margin" ? (
                <>{h.name} (the readings point to a {fmt.g(h.cut_g)} g cut, but with this many trays it could
                  still be chance; it will show once more trays confirm it)</>
              ) : (
                <>{h.name} (the readings point to a {fmt.g(h.cut_g)} g cut, but the model tends to read about{" "}
                  {fmt.g(h.bias_allowance_g)} g high here, which could explain it)</>
              )}
            </span>
          ))}
          .{held.some((h) => h.reason === "bias") && " Weigh a few of these plates to confirm first."}
        </p>
      )}
    </div>
  );
}

function money(x: number) {
  return "S$" + fmt.int(Math.round(x));
}

function SuggestionText({ s, cost }: { s: Suggestion; cost?: number | null }) {
  return (
    <div>
      <div className="what">
        {s.kind === "cut" ? (
          <>{s.name}: <span className="arrow">{s.current_portion_g} g → {s.suggested_portion_g} g</span></>
        ) : (
          <>{s.name}: <span className="arrow">add a {s.suggested_portion_g} g small serving</span></>
        )}
      </div>
      <div className="why">
        {fmt.pct(s.waste_share)} of each serving is left ·{" "}
        <span className="saving">
          saves about {s.projected_saving_kg_per_week.toFixed(1)} kg
          {cost ? ` (≈ ${money(s.projected_saving_kg_per_week * cost)})` : ""} a week
        </span>
        <span className="fine"> on scanned trays</span>
        {s.saving_kg_per_week_all_sold ? (
          <span className="fine"> (≈ <strong>{s.saving_kg_per_week_all_sold.toFixed(1)} kg</strong> across every plate sold)</span>
        ) : null}
        <span className="fine">
          {" "}·{" "}
          {s.kind === "cut"
            ? `still enough for ${fmt.pct(1 - s.share_wanting_more)} of diners; the rest ask for a top-up`
            : `${fmt.pct(s.small_takers_share ?? 0)} of diners eat ${s.suggested_portion_g} g or less, so would likely take it (the saving assumes they do)`}
          {" "}· from {s.trays} trays
          {(s.bias_allowance_g ?? 0) >= 1 && ` · allows for the model reading ~${fmt.g(s.bias_allowance_g!)} g high`}
        </span>
      </div>
    </div>
  );
}

/** Advice on the part of the dish that comes back, from the staff's "mostly left" taps. With a cut to the
 * whole serving already suggested, it only says where to take that cut from: one number per card. */
function PartAdvice({ m, servingCutG }: { m: NonNullable<Suggestion["mostly_left"]>; servingCutG?: number }) {
  const part = LEFTOVER_LABEL[m.kind].toLowerCase();
  if (servingCutG != null) {
    return (
      <div className="part-advice">
        <strong>Mostly {part} comes back</strong> ({fmt.pct(m.share)} of {m.tagged} tagged plates), so take{" "}
        {m.median_left_g != null && servingCutG > m.median_left_g ? "most of the" : "the"}{" "}
        {fmt.g(servingCutG)} g from the {m.kind === "sides" ? "side" : part}
        {m.kind === "sides" ? ", or make it optional" : ", with more on request"}.
        {m.median_left_g != null && (
          <span className="fine"> On those plates a median of {fmt.g(m.median_left_g)} g comes back.</span>
        )}
      </div>
    );
  }
  const action = m.cut_g
    ? m.kind === "sides"
      ? <>serve the side about <strong>{m.cut_g} g smaller</strong>, or make it optional</>
      : <>serve about <strong>{m.cut_g} g less {part}</strong> by default, more on request</>
    : m.kind === "sides" ? <>make the side optional</> : <>serve less {part} by default, more on request</>;
  return (
    <div className="part-advice">
      <strong>Mostly {part} comes back</strong> ({fmt.pct(m.share)} of {m.tagged} tagged plates): {action}.
      {m.cut_g != null && m.median_left_g != null && (
        <span className="fine">
          {" "}On those plates a median of {fmt.g(m.median_left_g)} g comes back; the cut is about half of that
          {m.saving_kg_per_week != null && <>, saving at least {m.saving_kg_per_week.toFixed(1)} kg a week</>}.
        </span>
      )}
    </div>
  );
}

function signedPct(x: number) {
  const v = Math.round(x * 100);
  return `${v < 0 ? "−" : v > 0 ? "+" : ""}${Math.abs(v)}%`;
}

// Wait this long after a change before judging it: day-to-day noise is larger than a week's effect.
const MIN_DAYS_AFTER = 3;

function Impact({ stats }: { stats: Stats }) {
  const ready = (c: Stats["portion_changes"][number]) =>
    c.before_avg_waste_g != null && c.after_avg_waste_g != null && c.trays_after >= 5 && (c.days_after ?? 0) >= MIN_DAYS_AFTER;
  const done = stats.portion_changes.filter(ready);
  const waiting = stats.portion_changes.filter((c) => !ready(c));
  if (stats.portion_changes.length === 0) return null;
  return (
    <div className="card">
      <h2>Did it work?</h2>
      <p className="card-sub">
        Waste per tray in the two weeks before and after each change, against dishes that didn't change
      </p>
      {waiting.map((c) => (
        <p key={"w" + c.changed_at + c.menu_item_id} className="why">
          {c.name}: {c.kind === "small_option" ? `small serving added` : `${c.old_g} g → ${c.new_g} g`} on{" "}
          {fmt.date(c.changed_at)}. The check appears after {MIN_DAYS_AFTER} days and at least 5 trays.
        </p>
      ))}
      {done.map((c) => {
        const before = c.before_avg_waste_g!, after = c.after_avg_waste_g!;
        // No percentage when "before" was zero (every plate came back clean): grams only.
        const change = before > 0 ? (after - before) / before : null;
        return (
          <div key={c.changed_at + c.menu_item_id} style={{ marginBottom: 8 }}>
            <div style={{ fontWeight: 600 }}>
              {c.name} ·{" "}
              {c.kind === "small_option" ? `added a ${c.new_g} g small serving` : `${c.old_g} g → ${c.new_g} g`} on{" "}
              {fmt.date(c.changed_at)}
            </div>
            <div className="impact">
              <span className="big">{fmt.g(before)} g → {fmt.g(after)} g</span>
              {change != null && (
                <span className={change < 0 ? "delta-good" : ""}>
                  {change < 0 ? "▼" : "▲"} {Math.abs(Math.round(change * 100))}% per tray
                </span>
              )}
            </div>
            {c.comparison_before_avg_waste_g != null && c.comparison_after_avg_waste_g != null && c.net_change_share != null && (
              <div className="why">
                Other dishes over the same weeks: {fmt.g(c.comparison_before_avg_waste_g)} g →{" "}
                {fmt.g(c.comparison_after_avg_waste_g)} g. Net effect of the change:{" "}
                <strong>
                  {c.net_change_share < 0 ? "−" : "+"}
                  {Math.abs(Math.round(c.net_change_share * 100))}%
                </strong>{" "}
                waste per tray
                {c.net_change_interval ? (
                  <>
                    {" "}(95% range {signedPct(c.net_change_interval[0])} to {signedPct(c.net_change_interval[1])}).{" "}
                    {c.net_change_interval[0] > 0 || c.net_change_interval[1] < 0
                      ? c.net_change_share < 0 ? "A clear fall." : "A clear rise."
                      : "Not clear yet: the range includes no change, so wait for more trays."}
                  </>
                ) : "."}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
