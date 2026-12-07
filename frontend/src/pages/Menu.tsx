import { useEffect, useState } from "react";
import { api, type MenuItem } from "../api";

export default function Menu() {
  const [menu, setMenu] = useState<MenuItem[]>([]);
  const [drafts, setDrafts] = useState<Record<number, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [form, setForm] = useState({ name: "", stall: "", portion_g: "", inedible_g: "0" });

  useEffect(() => {
    api.menu().then(setMenu).catch((e) => setError(e.message));
  }, []);

  async function savePortion(m: MenuItem) {
    const value = Number(drafts[m.id]);
    if (!value || value === m.portion_g) return;
    try {
      const updated = await api.updateMenu(m.id, { portion_g: value });
      setMenu((ms) => ms.map((x) => (x.id === m.id ? updated : x)));
      setDrafts(({ [m.id]: _, ...rest }) => rest);
      setSaved(`${m.name}: serving changed to ${value} g. The dashboard will compare waste before and after.`);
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
      setMenu((ms) => [...ms, item].sort((a, b) => a.name.localeCompare(b.name)));
      setForm({ name: "", stall: "", portion_g: "", inedible_g: "0" });
      setError(null);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  return (
    <div className="stack">
      <div>
        <h1>Menu & portions</h1>
        <p className="sub">
          Standard servings are what leftovers are measured against. Changing one is logged, so its effect on waste shows up on the dashboard.
        </p>
      </div>
      {error && <div className="banner error" role="alert">{error}</div>}
      {saved && <div className="banner ok" role="status">{saved}</div>}

      <div className="card" style={{ overflowX: "auto" }}>
        <table>
          <thead>
            <tr><th>Dish</th><th className="hide-sm">Stall</th><th className="num">Serving, g</th><th className="num">Bones/shells, g</th><th /></tr>
          </thead>
          <tbody>
            {menu.map((m) => (
              <tr key={m.id}>
                <td>{m.name}</td>
                <td className="hide-sm" style={{ color: "var(--ink-2)" }}>{m.stall}</td>
                <td className="num">
                  <input
                    className="inline" type="number" min={1} aria-label={`${m.name} serving in grams`}
                    value={drafts[m.id] ?? String(m.portion_g)}
                    onChange={(e) => setDrafts((d) => ({ ...d, [m.id]: e.target.value }))}
                  />
                </td>
                <td className="num">{m.inedible_g}</td>
                <td className="num">
                  {drafts[m.id] != null && Number(drafts[m.id]) !== m.portion_g && (
                    <button className="btn small primary" onClick={() => savePortion(m)}>Save</button>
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
