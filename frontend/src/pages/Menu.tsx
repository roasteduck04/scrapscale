import { useEffect, useState } from "react";
import { api, type MenuItem } from "../api";

export default function Menu() {
  const [menu, setMenu] = useState<MenuItem[] | null>(null);
  const [drafts, setDrafts] = useState<Record<number, string>>({});
  const [inedible, setInedible] = useState<Record<number, string>>({});
  // plates of the dish sold a day (optional): the dashboard then shows savings across every plate sold
  const [sold, setSold] = useState<Record<number, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  // a serving edit waiting for "real change or correction?" (three answers, so not window.confirm)
  const [ask, setAsk] = useState<{ m: MenuItem; portion: number } | null>(null);
  const [form, setForm] = useState({ name: "", stall: "", portion_g: "", inedible_g: "0" });

  useEffect(() => {
    api.menu().then(setMenu).catch((e) => setError((e as Error).message));
  }, []);
  useEffect(() => {
    if (!saved) return;
    const t = setTimeout(() => setSaved(null), 6000);
    return () => clearTimeout(t);
  }, [saved]);

  const changed = (m: MenuItem) =>
    (drafts[m.id] != null && Number(drafts[m.id]) !== m.portion_g) ||
    (inedible[m.id] != null && Number(inedible[m.id]) !== m.inedible_g) ||
    (sold[m.id] != null && Number(sold[m.id] || 0) !== (m.plates_per_day ?? 0));

  async function save(m: MenuItem, correction?: boolean) {
    const portion = drafts[m.id] != null ? Number(drafts[m.id]) : m.portion_g;
    const bones = inedible[m.id] != null ? Number(inedible[m.id]) : m.inedible_g;
    const perDay = sold[m.id] != null ? Number(sold[m.id] || 0) : (m.plates_per_day ?? 0);
    if (!portion || portion < 1 || bones < 0 || bones >= portion) {
      setError(`${m.name}: the serving must be at least 1 g and more than the bones and shells.`);
      return;
    }
    if (!Number.isFinite(perDay) || perDay < 0) {
      setError(`${m.name}: plates sold a day can't be negative (leave it blank if you don't know).`);
      return;
    }
    const patch: { portion_g?: number; inedible_g?: number; plates_per_day?: number; correction?: boolean } = {};
    if (portion !== m.portion_g) {
      if (correction == null) {  // a typo fix must not show up on the dashboard as a portion change
        setAsk({ m, portion });
        return;
      }
      patch.portion_g = portion;
      patch.correction = correction;
    }
    setAsk(null);
    if (bones !== m.inedible_g) patch.inedible_g = bones;
    if (perDay !== (m.plates_per_day ?? 0)) patch.plates_per_day = perDay;
    if (!Object.keys(patch).length) return;
    try {
      const updated = await api.updateMenu(m.id, patch);
      setMenu((ms) => (ms ?? []).map((x) => (x.id === m.id ? updated : x)));
      setDrafts(({ [m.id]: _, ...rest }) => rest);
      setInedible(({ [m.id]: _, ...rest }) => rest);
      setSold(({ [m.id]: _, ...rest }) => rest);
      const parts = [
        patch.portion_g == null ? null : updated.logged_change
          ? `serving changed to ${portion} g (the dashboard will compare waste before and after)`
          : `serving set to ${portion} g (not tracked as a portion change)`,
        patch.inedible_g == null ? null : `bones and shells set to ${bones} g`,
        patch.plates_per_day == null ? null : perDay ? `${perDay} plates sold a day` : "plates sold a day cleared",
      ].filter(Boolean);
      setSaved(`${m.name}: ${parts.join("; ")}.`);
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function add(e: React.FormEvent) {
    e.preventDefault();
    try {
      const item = await api.addMenu({
        name: form.name, stall: form.stall, portion_g: Number(form.portion_g), inedible_g: Number(form.inedible_g || 0),
      });
      setMenu((ms) => [...(ms ?? []), item].sort((a, b) => a.name.localeCompare(b.name)));
      setForm({ name: "", stall: "", portion_g: "", inedible_g: "0" });
      setError(null);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function unwatch(m: MenuItem) {
    try {
      const updated = await api.updateMenu(m.id, { watch: false });
      setMenu((ms) => (ms ?? []).map((x) => (x.id === m.id ? updated : x)));
      setSaved(`${m.name}: no longer watched; the scan page counts it per week again.`);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function remove(m: MenuItem) {
    if (!window.confirm(`Take ${m.name} off the menu? Its past trays stay in the dashboard.`)) return;
    try {
      await api.archiveMenu(m.id);
      setMenu((ms) => (ms ?? []).filter((x) => x.id !== m.id));
      setSaved(`${m.name} removed from the menu.`);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  const onEnter = (m: MenuItem) => (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && changed(m)) save(m);
  };

  return (
    <div className="stack">
      <div>
        <h1>Menu & portions</h1>
        <p className="sub">
          Standard servings are what leftovers are measured against. Once a dish has trays, a real change of serving is
          logged, so its effect on waste shows up on the dashboard; setting up the menu and fixing typos log nothing. "Sold a day" is optional: with it, the dashboard
          shows savings across every plate sold, not only the ones staff scan.
        </p>
      </div>
      {error && <div className="banner error" role="alert">{error}</div>}
      {saved && <div className="banner ok" role="status">{saved}</div>}
      {ask && (
        <div className="banner warn" role="alertdialog" aria-label="Real change or correction?">
          <div className="stack" style={{ gap: 8 }}>
            <span>Is the kitchen now serving <strong>{ask.portion} g</strong> of {ask.m.name} instead of {ask.m.portion_g} g?</span>
            <div className="btn-row" style={{ flexWrap: "wrap" }}>
              <button className="btn primary small" onClick={() => save(ask.m, false)}>Yes, a real change (check if it cut waste)</button>
              <button className="btn small" onClick={() => save(ask.m, true)}>No, correcting a wrong number</button>
              <button className="btn small" onClick={() => setAsk(null)}>Cancel</button>
            </div>
          </div>
        </div>
      )}

      <div className="card" style={{ overflowX: "auto" }}>
        <table>
          <thead>
            <tr><th>Dish</th><th className="hide-sm">Stall</th><th className="num">Serving, g</th><th className="num">Bones, shells, g</th>
              <th className="num" title="Optional: the dashboard then shows savings across every plate sold, not only the scanned ones">Sold a day</th><th /></tr>
          </thead>
          <tbody>
            {menu === null && (
              <tr><td colSpan={6} style={{ color: "var(--ink-2)" }}>Loading the menu…</td></tr>
            )}
            {menu?.length === 0 && (
              <tr><td colSpan={6} style={{ color: "var(--ink-2)" }}>No dishes yet. Add the first one below.</td></tr>
            )}
            {(menu ?? []).map((m) => (
              <tr key={m.id}>
                <td>
                  {m.name}
                  {m.watch_since && (
                    <>
                      {" "}<span className="fine" title="Picked for a pilot change: the scan page asks for about 20 a day">· watching</span>{" "}
                      <button className="linkbtn" onClick={() => unwatch(m)} aria-label={`Stop watching ${m.name}`}>stop</button>
                    </>
                  )}
                </td>
                <td className="hide-sm" style={{ color: "var(--ink-2)" }}>{m.stall}</td>
                <td className="num">
                  <input
                    className="inline" type="number" min={1} aria-label={`${m.name} serving in grams`}
                    value={drafts[m.id] ?? String(m.portion_g)} onKeyDown={onEnter(m)}
                    onChange={(e) => setDrafts((d) => ({ ...d, [m.id]: e.target.value }))}
                  />
                </td>
                <td className="num">
                  <input
                    className="inline" type="number" min={0} aria-label={`${m.name} bones and shells in grams`}
                    value={inedible[m.id] ?? String(m.inedible_g)} onKeyDown={onEnter(m)}
                    onChange={(e) => setInedible((d) => ({ ...d, [m.id]: e.target.value }))}
                  />
                </td>
                <td className="num">
                  <input
                    className="inline" type="number" min={0} placeholder="–" aria-label={`${m.name} plates sold a day`}
                    value={sold[m.id] ?? (m.plates_per_day ? String(m.plates_per_day) : "")} onKeyDown={onEnter(m)}
                    onChange={(e) => setSold((d) => ({ ...d, [m.id]: e.target.value }))}
                  />
                </td>
                <td className="num">
                  {changed(m) ? (
                    <button className="btn small primary" onClick={() => save(m)}>Save</button>
                  ) : (
                    <button className="linkbtn" onClick={() => remove(m)} aria-label={`Remove ${m.name} from the menu`}>Remove</button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <form className="card" onSubmit={add}>
        <h2 style={{ marginBottom: 12 }}>Add a dish</h2>
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", alignItems: "end" }}>
          <div className="field"><label htmlFor="n">Name</label>
            <input id="n" type="text" required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></div>
          <div className="field"><label htmlFor="s">Stall</label>
            <input id="s" type="text" value={form.stall} onChange={(e) => setForm({ ...form, stall: e.target.value })} /></div>
          <div className="field"><label htmlFor="p">Serving, g</label>
            <input id="p" type="number" required min={1} value={form.portion_g} onChange={(e) => setForm({ ...form, portion_g: e.target.value })} /></div>
          <div className="field"><label htmlFor="i">Bones/shells, g</label>
            <input id="i" type="number" min={0} value={form.inedible_g} onChange={(e) => setForm({ ...form, inedible_g: e.target.value })} /></div>
          <button className="btn primary" type="submit">Add</button>
        </div>
      </form>
    </div>
  );
}
