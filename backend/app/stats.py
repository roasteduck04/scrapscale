"""Waste analytics for the operator dashboard."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

# A dish gets a portion suggestion when, over the window, at least this many trays were seen and
# on average at least this share of the serving came back as avoidable waste.
MIN_TRAYS = 10
MIN_WASTE_SHARE = 0.15
# Suggested serving = average amount actually eaten x this headroom, rounded to 10 g.
HEADROOM = 1.10


def _avoidable(leftover_g: float, inedible_g: float) -> float:
    return max(0.0, leftover_g - inedible_g)


def _rows(conn: sqlite3.Connection, since: str, until: str):
    return conn.execute(
        """SELECT t.*, m.name, m.stall, m.inedible_g, m.portion_g AS current_portion_g
           FROM trays t JOIN menu_items m ON m.id = t.menu_item_id
           WHERE t.created_at >= ? AND t.created_at < ? ORDER BY t.created_at""",
        (since, until),
    ).fetchall()


def window(conn: sqlite3.Connection, days: int, now: datetime | None = None) -> tuple[str, str]:
    if now is None:
        last = conn.execute("SELECT MAX(created_at) FROM trays").fetchone()[0]
        now = datetime.fromisoformat(last) if last else datetime.now()
    end = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (end - timedelta(days=days)).isoformat(), end.isoformat()


def summary(conn: sqlite3.Connection, days: int = 28, now: datetime | None = None) -> dict:
    since, until = window(conn, days, now)
    rows = _rows(conn, since, until)

    total = len(rows)
    waste_g = sum(_avoidable(r["leftover_g"], r["inedible_g"]) for r in rows)
    served_g = sum(r["portion_g"] for r in rows)

    dishes: dict[int, dict] = {}
    daily: dict[str, dict] = {}
    for r in rows:
        w = _avoidable(r["leftover_g"], r["inedible_g"])
        d = dishes.setdefault(r["menu_item_id"], {
            "menu_item_id": r["menu_item_id"], "name": r["name"], "stall": r["stall"],
            "portion_g": r["current_portion_g"], "inedible_g": r["inedible_g"],
            "trays": 0, "waste_g": 0.0, "served_g": 0.0,
            # trays served at today's portion: the only fair basis for a new suggestion
            "current_trays": 0, "current_waste_g": 0.0,
        })
        d["trays"] += 1
        d["waste_g"] += w
        d["served_g"] += r["portion_g"]
        if r["portion_g"] == r["current_portion_g"]:
            d["current_trays"] += 1
            d["current_waste_g"] += w
        day = daily.setdefault(r["created_at"][:10], {"date": r["created_at"][:10], "trays": 0, "waste_g": 0.0, "served_g": 0.0})
        day["trays"] += 1
        day["waste_g"] += w
        day["served_g"] += r["portion_g"]

    by_dish = []
    for d in dishes.values():
        d["avg_waste_g"] = d["waste_g"] / d["trays"]
        d["waste_share"] = d["waste_g"] / d["served_g"] if d["served_g"] else 0.0
        d["share_of_total"] = d["waste_g"] / waste_g if waste_g else 0.0
        by_dish.append(d)
    by_dish.sort(key=lambda d: d["waste_g"], reverse=True)

    days_list = sorted(daily.values(), key=lambda d: d["date"])
    for d in days_list:
        d["waste_share"] = d["waste_g"] / d["served_g"] if d["served_g"] else 0.0

    methods = dict(conn.execute(
        "SELECT method, COUNT(*) FROM trays WHERE created_at >= ? AND created_at < ? GROUP BY method",
        (since, until)).fetchall())

    return {
        "window": {"days": days, "since": since, "until": until},
        "totals": {
            "trays": total,
            "waste_kg": waste_g / 1000,
            "waste_share": waste_g / served_g if served_g else 0.0,
            "avg_waste_g": waste_g / total if total else 0.0,
        },
        "by_dish": by_dish,
        "daily": days_list,
        "suggestions": suggestions(by_dish, days),
        "portion_changes": portion_change_impact(conn),
        "methods": methods,
    }


def suggestions(by_dish: list[dict], days: int) -> list[dict]:
    out = []
    for d in by_dish:
        # Judge only trays served at the current portion; older ones reflect a serving that no longer exists.
        n = d.get("current_trays", d["trays"])
        if n < MIN_TRAYS:
            continue
        avg_waste = d.get("current_waste_g", d["avg_waste_g"] * n) / n
        share = avg_waste / d["portion_g"]
        if share < MIN_WASTE_SHARE:
            continue
        eaten = d["portion_g"] - avg_waste
        new_portion = max(10.0, round(eaten * HEADROOM / 10) * 10)
        if new_portion >= d["portion_g"]:
            continue
        trays_per_week = d["trays"] / days * 7
        out.append({
            "menu_item_id": d["menu_item_id"],
            "name": d["name"],
            "current_portion_g": d["portion_g"],
            "suggested_portion_g": new_portion,
            "waste_share": share,
            # Assumes diners eat the same amount after the change; the before/after
            # comparison in portion_changes checks that assumption with real data.
            "projected_saving_kg_per_week": (d["portion_g"] - new_portion) * trays_per_week / 1000,
        })
    return sorted(out, key=lambda s: s["projected_saving_kg_per_week"], reverse=True)


def portion_change_impact(conn: sqlite3.Connection, days: int = 14) -> list[dict]:
    """Average avoidable waste per tray in the `days` before vs after each portion change."""
    out = []
    changes = conn.execute(
        """SELECT p.*, m.name, m.inedible_g FROM portion_changes p
           JOIN menu_items m ON m.id = p.menu_item_id ORDER BY p.changed_at""").fetchall()
    for c in changes:
        at = datetime.fromisoformat(c["changed_at"])

        def avg(since: datetime, until: datetime):
            rows = conn.execute(
                "SELECT leftover_g FROM trays WHERE menu_item_id = ? AND created_at >= ? AND created_at < ?",
                (c["menu_item_id"], since.isoformat(), until.isoformat())).fetchall()
            vals = [_avoidable(r["leftover_g"], c["inedible_g"]) for r in rows]
            return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

        before, n_before = avg(at - timedelta(days=days), at)
        after, n_after = avg(at, at + timedelta(days=days))
        out.append({
            "menu_item_id": c["menu_item_id"], "name": c["name"], "changed_at": c["changed_at"],
            "old_g": c["old_g"], "new_g": c["new_g"],
            "before_avg_waste_g": before, "after_avg_waste_g": after,
            "trays_before": n_before, "trays_after": n_after,
        })
    return out
