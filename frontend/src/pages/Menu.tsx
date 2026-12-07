import { useEffect, useState } from "react";
import { api, type MenuItem } from "../api";

export default function Menu() {
  const [menu, setMenu] = useState<MenuItem[]>([]);
  const [drafts, setDrafts] = useState<Record<number, string>>({});
  const [inedible, setInedible] = useState<Record<number, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [form, setForm] = useState({ name: "", stall: "", portion_g: "", inedible_g: "0" });

  useEffect(() => {
    api.menu().then(setMenu).catch((e) => setError(e.message));
  }, []);

  const changed = (m: MenuItem) =>
    (drafts[m.id] != null && Number(drafts[m.id]) !== m.portion_g) ||
    (inedible[m.id] != null && Number(inedible[m.id]) !== m.inedible_g);

  async function save(m: MenuItem) {
    const portion = drafts[m.id] != null ? Number(drafts[m.id]) : m.portion_g;
    const bones = inedible[m.id] != null ? Number(inedible[m.id]) : m.inedible_g;
    if (!portion || portion < 1 || bones < 0 || bones >= portion) {
      setError(`${m.name}: the serving must be at least 1 g and more than the bones and shells.`);
      return;
    }
    const patch: { portion_g?: number; inedible_g?: number } = {};
    if (portion !== m.portion_g) patch.portion_g = portion;
    if (bones !== m.inedible_g) patch.inedible_g = bones;
    if (!Object.keys(patch).length) return;
    try {
      const updated = await api.updateMenu(m.id, patch);
      setMenu((ms) => ms.map((x) => (x.id === m.id ? updated : x)));
      setDrafts(({ [m.id]: _, ...rest }) => rest);
      setInedible(({ [m.id]: _, ...rest }) => rest);
      setSaved(patch.portion_g != null
        ? `${m.name}: serving changed to ${portion} g. The dashboard will compare waste before and after.`
        : `${m.name}: bones and shells set to ${bones} g.`);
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
                <td className="num">
                  <input
                    className="inline" type="number" min={0} aria-label={`${m.name} bones and shells in grams`}
                    value={inedible[m.id] ?? String(m.inedible_g)}
                    onChange={(e) => setInedible((d) => ({ ...d, [m.id]: e.target.value }))}
                  />
                </td>
                <td className="num">
                  {changed(m) && (
                    <button className="btn small primary" onClick={() => save(m)}>Save</button>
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
