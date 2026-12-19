"""How precisely the pilot's before/after check reads a portion change, on random simulated canteens.

Usage:  python -m ml.pilot_precision [--histories 60]     (about 20 seconds)

Each history is 28 simulated days with one planted change (backend.app.seed). Two questions:
  * recovery: with every simulated tray, what net change does the app report, and how often does its 95%
    range hold the planted effect?
  * half width: how wide is that range with the pilot's scans (two weeks a side): the changed dish at 20 a
    day (280 a side) or 30 a week (60), the other dishes at 30 a week (60)?
Merges into ml/results/metrics.json under "pilot_precision".
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

METRICS = Path("ml/results/metrics.json")
END = datetime(2026, 12, 15, 21)  # any fixed end date: the histories differ by their random stream
SIDES = (60, 280)


def one(seed_: int) -> dict:
    from backend.app import db, seed, stats

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        conn = db.connect(Path(d) / "t.db")
        seed.seed_menu(conn)
        seed.simulate(conn, 28, seed=seed_, end=END)
        change = stats.portion_change_impact(conn, now=END)[0]
        dish, at = conn.execute("SELECT menu_item_id, changed_at FROM portion_changes").fetchone()
        rows = conn.execute("SELECT menu_item_id, leftover_g, inedible_g, created_at FROM trays").fetchall()
        conn.close()
    side: dict[bool, dict[int, list[float]]] = {False: {}, True: {}}
    for item, left, bones, when in rows:
        side[when >= at].setdefault(item, []).append(max(0.0, left - (bones or 0)))
    rng, half = random.Random(seed_), {}
    for n in SIDES:
        changed = [rng.sample(side[s][dish], min(n, len(side[s][dish]))) for s in (False, True)]
        others = [[x for m, v in sorted(side[s].items()) if m != dish for x in rng.sample(v, min(60, len(v)))]
                  for s in (False, True)]
        lo, hi = stats._net_interval(*changed, *others)
        half[n] = (hi - lo) / 2
    return {"net": change["net_change_share"], "range": change["net_change_interval"], "half": half}


def main():
    from backend.app import seed

    ap = argparse.ArgumentParser()
    ap.add_argument("--histories", type=int, default=60)
    n = ap.parse_args().histories
    with ProcessPoolExecutor(min(6, os.cpu_count() or 1)) as ex:
        runs = list(ex.map(one, range(n)))
    planted = seed.planted_effect()
    out = {
        "what": "the app's before/after check on random simulated canteens with one planted change",
        "histories": n,
        "planted_net_change": round(planted, 3),
        "mean_net_change": round(statistics.mean(r["net"] for r in runs), 3),
        "range_holds_planted": sum(r["range"][0] <= planted <= r["range"][1] for r in runs),
        "half_width_points": {f"{k}_a_side": round(100 * statistics.mean(r["half"][k] for r in runs), 1) for k in SIDES},
    }
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    m["pilot_precision"] = out
    METRICS.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
