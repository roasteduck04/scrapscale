"""Waste analytics for the operator dashboard."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta

import numpy as np

# A dish gets a portion suggestion when, over the window, at least this many trays were seen and
# on average at least this share of the serving came back as avoidable waste.
MIN_TRAYS = 30   # about what a week of sampling in quiet moments gives per dish
# A cut smaller than this isn't worth retraining staff for (and is inside ladling noise).
MIN_CUT_G = 20
MIN_CUT_SHARE = 0.05
# Below this many days of data a yearly figure would be a guess from a single day or two.
MIN_DAYS_FOR_YEARLY = 7
MIN_FOCUS_TRAYS_PER_DAY = 10  # the daily chart plots the changed dish only on days with this many of its trays
FOCUS_MIN_DAYS_AFTER, FOCUS_MIN_TRAYS_AFTER = 3, 5  # as the dashboard's "Did it work?" verdict
MIN_WASTE_SHARE = 0.15
# Suggested serving: enough for this share of diners (a percentile of the amount actually eaten),
# rounded up to 10 g. The rest can ask for a free top-up, so nobody goes hungry.
COVER_SHARE = 0.85
# Second kind of advice: where many diners eat much less than the standard serving, offer a small
# serving (this share of the standard) alongside it, if at least MIN_SMALL_TAKERS of diners would fit.
SMALL_SERVING = 0.7
MIN_SMALL_TAKERS = 0.30
# Climate cost of wasted food, kg CO2e per kg. Derived from Qian et al. (2022), Ecosystem Health and
# Sustainability 8(1): 2.51 Mt CO2e for 1.55 Mt of food wasted in Chinese university canteens in 2018
# (a canteen food mix; it covers producing the food, not its disposal).
CO2E_PER_KG = 2.51 / 1.55
# "Mostly left" tags: name the component when one kind is at least this share of tagged trays.
MIN_TAGGED = 10
MIN_KIND_SHARE = 0.5


def _avoidable(leftover_g: float, inedible_g: float) -> float:
    return max(0.0, leftover_g - inedible_g)


# SQL condition that leaves out the simulated demo history (for a "real trays only" view)
REAL_ONLY = "t.method != 'simulated'"


def _rows(conn: sqlite3.Connection, since: str, until: str, real_only: bool = False, stall: str | None = None):
    return conn.execute(
        f"""SELECT t.*, m.name, m.stall, m.archived, COALESCE(t.inedible_g, m.inedible_g) AS bones_g,
                  m.inedible_g AS menu_inedible_g, m.portion_g AS current_portion_g,
                  m.plates_per_day, m.watch_since
           FROM trays t JOIN menu_items m ON m.id = t.menu_item_id
           WHERE t.created_at >= ? AND t.created_at < ? {"AND " + REAL_ONLY if real_only else ""}
                 {"AND m.stall = ?" if stall else ""}
           ORDER BY t.created_at""",
        (since, until, *([stall] if stall else [])),
    ).fetchall()


def stalls(conn: sqlite3.Connection) -> list[str]:
    """Stalls on the current menu, for the dashboard's filter."""
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT stall FROM menu_items WHERE archived = 0 AND stall != '' ORDER BY stall")]


def window(conn: sqlite3.Connection, days: int, now: datetime | None = None) -> tuple[str, str]:
    if now is None:
        last = conn.execute("SELECT MAX(created_at) FROM trays").fetchone()[0]
        now = datetime.fromisoformat(last) if last else datetime.now()
    end = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return (end - timedelta(days=days)).isoformat(), end.isoformat()


def summary(conn: sqlite3.Connection, days: int = 28, now: datetime | None = None,
            bias_at: Callable[[float], float | None] | None = None, real_only: bool = False,
            cost_per_kg: float | None = None, stall: str | None = None) -> dict:
    """bias_at(grams): how far the model tends to read high (+) at that reading, from held-out test
    plates. Advice is then checked against that over-read (see suggestions). None: no such check."""
    since, until = window(conn, days, now)
    rows = _rows(conn, since, until, real_only, stall)
    # Rates (per week, per year) use the days the window actually covers: in the first week of a pilot a
    # 28-day view would otherwise divide one week of trays by four weeks.
    covered = days
    if rows:
        first = datetime.fromisoformat(rows[0]["created_at"]).replace(hour=0, minute=0, second=0, microsecond=0)
        covered = max(1, min(days, (datetime.fromisoformat(until) - first).days))

    total = len(rows)
    # bones/shells as they were when each tray was scanned, so editing the menu doesn't rewrite history
    waste_g = sum(_avoidable(r["leftover_g"], r["bones_g"]) for r in rows)
    served_g = sum(r["portion_g"] for r in rows)

    dishes: dict[int, dict] = {}
    daily: dict[str, dict] = {}
    last = _focus_change(conn, rows, since, until)
    focus_ids = {i for i in (last["menu_item_id"], last["new_item_id"]) if i is not None} if last else set()
    focus_split = {"before": [0.0, 0.0], "after": [0.0, 0.0]}  # waste, served
    for r in rows:
        w = _avoidable(r["leftover_g"], r["bones_g"])
        d = dishes.setdefault(r["menu_item_id"], {
            "menu_item_id": r["menu_item_id"], "name": r["name"], "stall": r["stall"],
            "portion_g": r["current_portion_g"], "inedible_g": r["menu_inedible_g"],
            "archived": bool(r["archived"]), "plates_per_day": r["plates_per_day"],
            "watching": r["watch_since"] is not None,
            "trays": 0, "waste_g": 0.0, "served_g": 0.0,
            # trays served at today's portion: the only fair basis for a new suggestion
            "current_trays": 0, "current_waste_g": 0.0, "_eaten": [], "_waste": [], "_reading": [], "_tagged": {},
            "_by_day": {},
            "mostly_left": {},
        })
        kind = r["mostly_left"]
        if kind:
            d["mostly_left"][kind] = d["mostly_left"].get(kind, 0) + 1
            if r["portion_g"] == r["current_portion_g"]:
                d["_tagged"].setdefault(kind, []).append(w)
        d["trays"] += 1
        d["waste_g"] += w
        d["served_g"] += r["portion_g"]
        if r["portion_g"] == r["current_portion_g"]:
            d["current_trays"] += 1
            d["current_waste_g"] += w
            d["_eaten"].append(max(0.0, r["portion_g"] - w))
            d["_waste"].append(w)
            d["_by_day"].setdefault(datetime.fromisoformat(r["created_at"]).weekday(), []).append(w)
            if r["method"] in ("model", "simulated"):  # the bias allowance is about model readings
                d["_reading"].append(r["leftover_g"])
        day = daily.setdefault(r["created_at"][:10], {"date": r["created_at"][:10], "trays": 0, "waste_g": 0.0,
                                                      "served_g": 0.0, "focus_trays": 0, "focus_waste_g": 0.0,
                                                      "focus_served_g": 0.0})
        day["trays"] += 1
        day["waste_g"] += w
        day["served_g"] += r["portion_g"]
        if r["menu_item_id"] in focus_ids:
            day["focus_trays"] += 1
            day["focus_waste_g"] += w
            day["focus_served_g"] += r["portion_g"]
            side = focus_split["before" if r["created_at"] < last["changed_at"] else "after"]
            side[0] += w
            side[1] += r["portion_g"]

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
        # a day with only a couple of trays of the dish says little; leave a gap rather than a spike
        d["focus_waste_share"] = (d["focus_waste_g"] / d["focus_served_g"]
                                  if d["focus_trays"] >= MIN_FOCUS_TRAYS_PER_DAY else None)

    has_small = {r[0] for r in conn.execute(
        "SELECT menu_item_id FROM portion_changes WHERE kind = 'small_option'")}
    held_back: list[dict] = []
    advice = [a for a in suggestions(by_dish, covered, bias_at, held_back)
              if not (a["kind"] == "small_option" and a["menu_item_id"] in has_small)]
    # a dish with a card (e.g. a small serving) is not also listed as "not suggested yet" for its too-small cut
    shown = {a["menu_item_id"] for a in advice}
    held_back = [h for h in held_back if h["menu_item_id"] not in shown]
    # One card per dish: the biggest saving leads, other options for the same dish ride along with it.
    grouped: dict[int, dict] = {}
    for a in advice:  # already sorted by saving
        if a["menu_item_id"] in grouped:
            grouped[a["menu_item_id"]]["alternatives"].append(a)
        else:
            grouped[a["menu_item_id"]] = {**a, "alternatives": []}
    advice = list(grouped.values())
    # rank by the saving across every plate sold, but only when every suggested dish has its plates a day:
    # mixing a scaled-up saving with a sample-only one would rank by which dishes have a sales count
    if advice and all(a["saving_kg_per_week_all_sold"] for a in advice):
        advice.sort(key=lambda a: a["saving_kg_per_week_all_sold"], reverse=True)
    # one saving per dish (a cut and a small serving for the same dish overlap)
    per_dish_saving: dict[int, float] = {}
    per_dish_sold: dict[int, float] = {}  # across every plate sold where the menu gives plates a day
    for a in advice:
        per_dish_saving[a["menu_item_id"]] = a["projected_saving_kg_per_week"]  # the largest option
        per_dish_sold[a["menu_item_id"]] = a["saving_kg_per_week_all_sold"] or a["projected_saving_kg_per_week"]
    weekday = weekday_notes(by_dish)
    for d in by_dish:
        del d["_eaten"], d["_waste"], d["_reading"], d["_tagged"], d["_by_day"]

    # all methods (simulated too, for the dashboard's demo-data banner), for the stall in view
    methods = dict(conn.execute(
        f"""SELECT t.method, COUNT(*) FROM trays t JOIN menu_items m ON m.id = t.menu_item_id
            WHERE t.created_at >= ? AND t.created_at < ? {"AND m.stall = ?" if stall else ""} GROUP BY t.method""",
        (since, until, *([stall] if stall else []))).fetchall())

    return {
        "window": {"days": days, "since": since, "until": until, "days_with_data": covered},
        "totals": {
            "trays": total,
            "waste_kg": waste_g / 1000,
            "waste_share": waste_g / served_g if served_g else 0.0,
            "avg_waste_g": waste_g / total if total else 0.0,
            # the waste on scanned trays in this window, scaled to a year (a floor when only a sample
            # of trays is scanned); None until there is a week of data to scale from
            "per_year_kg": waste_g / 1000 / covered * 365 if covered >= MIN_DAYS_FOR_YEARLY else None,
            "suggested_saving_kg_per_year": sum(per_dish_saving.values()) * 52,
            # the same across every plate sold, for dishes whose plates a day are on the menu (None if none are)
            "suggested_saving_kg_per_year_all_sold": (sum(per_dish_sold.values()) * 52
                                                      if any(a["saving_kg_per_week_all_sold"] for a in advice) else None),
            "suggestions_with_plates_sold": sum(bool(a["saving_kg_per_week_all_sold"]) for a in advice),
            "co2e_per_kg": CO2E_PER_KG,
            # money: only when the site set its ingredient cost (PLATE_FOOD_COST_PER_KG)
            "food_cost_per_kg": cost_per_kg,
        },
        "by_dish": by_dish,
        "daily": days_list,
        # the dish plotted on its own in the daily chart (the latest portion change in view), if any
        "daily_focus": ({"menu_item_id": last["menu_item_id"], "name": last["name"], "changed_at": last["changed_at"],
                         # its waste rate before and after the change, inside this window
                         **{f"{k}_share": (v[0] / v[1] if v[1] else None) for k, v in focus_split.items()}}
                        if last else None),
        "suggestions": advice,
        # dishes that come back clearly more on one weekday: cook less of them that day
        "weekday_notes": weekday,
        # cuts the data points to but that are smaller than the model's typical error at these readings
        "held_back": held_back,
        "portion_changes": [c for c in portion_change_impact(conn, now=now, real_only=real_only)
                            if not stall or c["stall"] == stall],
        "real_only": real_only,
        "stall": stall,
        "min_trays": MIN_TRAYS,
        "methods": methods,
    }


DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MIN_DAY_TRAYS = 15        # trays of the dish on that weekday before a pattern is worth a note
MIN_DAY_EXCESS = 0.20     # at least 20% more waste per tray than on the dish's other days
# A canteen checks ~10 dishes x 7 days, so two standard errors would flag about two patterns by chance alone;
# 3.2 keeps the chance of any false note across all of them near 5%.
DAY_Z = 3.2


def weekday_notes(by_dish: list[dict]) -> list[dict]:
    """Weekdays on which a dish's waste per tray is clearly above its other days: at least MIN_DAY_EXCESS
    higher and more than DAY_Z standard errors of the difference, with MIN_DAY_TRAYS trays on that day.
    Only trays at today's serving count. The largest excess per dish, biggest first."""
    notes = []
    for d in by_dish:
        if d.get("archived"):
            continue
        best = None
        for day, vals in d.get("_by_day", {}).items():
            rest = [w for k, v in d["_by_day"].items() if k != day for w in v]
            if len(vals) < MIN_DAY_TRAYS or len(rest) < MIN_DAY_TRAYS:
                continue
            a, b = np.asarray(vals, float), np.asarray(rest, float)
            if b.mean() <= 0:
                continue
            excess = a.mean() / b.mean() - 1
            se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            if excess >= MIN_DAY_EXCESS and a.mean() - b.mean() > DAY_Z * se and (best is None or excess > best["excess"]):
                best = {"menu_item_id": d["menu_item_id"], "name": d["name"], "day": DAYS[day], "excess": float(excess),
                        "day_avg_g": float(a.mean()), "other_avg_g": float(b.mean()), "trays": len(vals)}
        if best:
            notes.append(best)
    return sorted(notes, key=lambda n: n["excess"], reverse=True)


def _focus_change(conn: sqlite3.Connection, rows, since: str, until: str):
    """The portion change the daily chart plots on its own (one dish's drop barely moves the canteen-wide
    line): the latest one in view that can already be judged (as the dashboard's "Did it work?" card: at
    least FOCUS_MIN_DAYS_AFTER days and FOCUS_MIN_TRAYS_AFTER trays since), else the latest one with trays
    in view. Only dishes in `rows`, so a stall filter or the real-only view picks from what is shown; a
    change just applied doesn't replace the one that already has a result. No upper bound on the change
    time: the window ends at midnight after the last tray, and a change made this morning before the
    first scan still belongs on the chart."""
    changes = conn.execute(
        "SELECT p.menu_item_id, p.new_item_id, p.changed_at, m.name FROM portion_changes p "
        "JOIN menu_items m ON m.id = p.menu_item_id WHERE p.changed_at >= ? "
        "ORDER BY p.changed_at DESC", (since,)).fetchall()
    end = datetime.fromisoformat(until)
    fallback = None
    for c in changes:
        ids = {i for i in (c["menu_item_id"], c["new_item_id"]) if i is not None}
        mine = [r for r in rows if r["menu_item_id"] in ids]
        if not mine:
            continue
        after = sum(r["created_at"] >= c["changed_at"] for r in mine)
        if after >= FOCUS_MIN_TRAYS_AFTER and end - datetime.fromisoformat(c["changed_at"]) >= timedelta(days=FOCUS_MIN_DAYS_AFTER):
            return c
        fallback = fallback or c
    return fallback


def _percentile(values: list[float], q: float) -> float:
    v = sorted(values)
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _top_leftover(d: dict, per_week_factor: float = 0.0, shift: float = 0.0) -> dict | None:
    """The component most often left, if one clearly dominates the tagged trays.

    Also suggests serving less of just that component: half the median amount left on plates tagged
    with it, rounded down to 10 g. Half, because some of those diners may still want part of it; the
    rest can ask for more. The saving counts only tagged plates, so it is a floor.
    """
    tags = d.get("mostly_left") or {}
    total = sum(tags.values())
    if total < MIN_TAGGED:
        return None
    kind, n = max(tags.items(), key=lambda kv: kv[1])
    if n / total < MIN_KIND_SHARE:
        return None
    out = {"kind": kind, "share": n / total, "tagged": total, "cut_g": None, "median_left_g": None,
           "saving_kg_per_week": None}
    left = d.get("_tagged", {}).get(kind) or []
    if len(left) >= MIN_TAGGED:
        median = max(0.0, _percentile(left, 0.5) - shift)  # allow for the model's over-read
        cut = math.floor(median / 2 / 10) * 10
        if cut >= 10:
            out.update(cut_g=float(cut), median_left_g=median,
                       saving_kg_per_week=sum(min(w, cut) for w in left) * per_week_factor / 1000)
    return out


def _upper_percentile(values: list[float], q: float, draws: int = 300, seed: int = 0) -> float:
    """Upper end of a 90% bootstrap range of a percentile: how high it could plausibly be with this many trays."""
    rng = np.random.default_rng(seed)
    a = np.asarray(values, float)
    boot = np.quantile(a[rng.integers(0, len(a), size=(draws, len(a)))], q, axis=1)
    return float(np.quantile(boot, 0.95))


def suggestions(by_dish: list[dict], days: int, bias_at: Callable[[float], float | None] | None = None,
                held_back: list[dict] | None = None) -> list[dict]:
    """Portion advice per dish.

    With bias_at, advice is computed as if the model over-reads by its known bias at this dish's
    typical reading (the true amount eaten is then higher), and the serving is set from the upper end of
    the 85th percentile's sampling range. Random per-plate errors largely average out over the trays; a
    bias doesn't, and it would make cuts too deep. A cut that vanishes under that check goes into
    held_back, so the dashboard can say "weigh some plates first"."""
    out = []
    for d in by_dish:
        if d.get("archived"):  # off the menu: its history stays on the dashboard, but no advice
            continue
        # Judge only trays served at the current portion; older ones reflect a serving that no longer exists.
        eaten, waste = d["_eaten"], d["_waste"]
        n = len(eaten)
        if n < MIN_TRAYS:
            continue
        share = sum(waste) / n / d["portion_g"]
        if share < MIN_WASTE_SHARE:
            continue
        per_week = n / _days_at_portion(d, days) * 7
        shift = 0.0
        if bias_at is not None and d.get("_reading"):  # a model bias says nothing about hand entries
            shift = max(0.0, bias_at(_percentile(d["_reading"], 0.5)) or 0.0)
        eaten_adj = [e + shift for e in eaten]
        waste_adj = [max(0.0, w - shift) for w in waste]
        common = {"menu_item_id": d["menu_item_id"], "name": d["name"], "current_portion_g": d["portion_g"],
                  "waste_share": share, "trays": n, "bias_allowance_g": shift, "watching": bool(d.get("watching")),
                  "mostly_left": _top_leftover(d, per_week / n, shift)}

        # 1. a smaller standard serving that still covers most diners
        raw_portion = max(10.0, math.ceil(_percentile(eaten, COVER_SHARE) / 10) * 10)
        target = _upper_percentile(eaten_adj, COVER_SHARE) if bias_at is not None else _percentile(eaten, COVER_SHARE)
        new_portion = max(10.0, math.ceil(target / 10) * 10)
        min_cut = max(MIN_CUT_G, MIN_CUT_SHARE * d["portion_g"])
        if d["portion_g"] - new_portion >= min_cut:
            cut = d["portion_g"] - new_portion
            # Only food that would have been thrown away counts as saved: a diner who leaves 20 g
            # saves 20 g, not the whole cut. Diners who eat more than the new serving get a top-up.
            saved = sum(min(w, cut) for w in waste_adj) / n
            out.append({**common, "kind": "cut", "suggested_portion_g": new_portion,
                        "share_wanting_more": sum(e > new_portion for e in eaten_adj) / n,
                        "projected_saving_kg_per_week": saved * per_week / 1000,
                        "saving_kg_per_week_all_sold": _all_sold(d, saved, per_week)})
        elif held_back is not None and min(new_portion, raw_portion) < d["portion_g"]:
            # "small": a cut too small to act on; "bias": the model's known over-read could explain it;
            # "margin": too few trays yet to be sure (the cut vanishes within the sampling margin)
            if new_portion < d["portion_g"]:
                reason, cut_g = "small", d["portion_g"] - new_portion
            else:
                cut_g = d["portion_g"] - raw_portion
                reason = "small" if cut_g < min_cut else "bias" if shift > 0 else "margin"
            held_back.append({"menu_item_id": d["menu_item_id"], "name": d["name"], "reason": reason,
                              "cut_g": cut_g, "bias_allowance_g": shift})

        # 2. a small serving offered alongside the standard one
        small = max(10.0, math.floor(d["portion_g"] * SMALL_SERVING / 10) * 10)
        takers = [(e, w) for e, w in zip(eaten_adj, waste_adj) if e <= small]
        if len(takers) / n >= MIN_SMALL_TAKERS:
            cut = d["portion_g"] - small
            saved = sum(min(w, cut) for _, w in takers) / n
            out.append({**common, "kind": "small_option", "suggested_portion_g": small,
                        "share_wanting_more": 0.0, "small_takers_share": len(takers) / n,
                        "projected_saving_kg_per_week": saved * per_week / 1000,
                        "saving_kg_per_week_all_sold": _all_sold(d, saved, per_week)})
    return sorted(out, key=lambda s: s["projected_saving_kg_per_week"], reverse=True)


def _all_sold(d: dict, saved_g_per_tray: float, scanned_per_week: float) -> float | None:
    """The saving across every plate sold, when the menu says how many a day (else None). Staff scan a
    sample; the sample's saving per tray applies to all plates. Never below the scanned trays' saving."""
    sold = d.get("plates_per_day")
    if not sold:
        return None
    return saved_g_per_tray * max(sold * 7, scanned_per_week) / 1000


def _days_at_portion(d: dict, days: int) -> float:
    """Days in the window the current portion was served (all of them unless it changed recently)."""
    return max(1.0, days * d["current_trays"] / d["trays"]) if d["trays"] else float(days)


def portion_change_impact(conn: sqlite3.Connection, days: int = 14, now: datetime | None = None,
                          real_only: bool = False) -> list[dict]:
    """Avoidable waste per tray in the `days` before vs after each portion change.

    Also reports the same for dishes whose portion did not change over those weeks (the comparison
    group), so a canteen-wide shift (exam weeks, a new supplier) isn't credited to the portion change.
    `net_change_share` is the change in waste per tray for the dish minus the comparison group's change,
    both as a share of their own "before" level.
    """
    out = []
    changes = conn.execute(
        """SELECT p.*, m.name, m.stall FROM portion_changes p
           JOIN menu_items m ON m.id = p.menu_item_id ORDER BY p.changed_at""").fetchall()
    all_changes = [(i, datetime.fromisoformat(c["changed_at"])) for c in changes
                   for i in (c["menu_item_id"], c["new_item_id"]) if i is not None]

    def avg(where: str, params: tuple, since: datetime, until: datetime):
        rows = conn.execute(
            f"""SELECT t.leftover_g, COALESCE(t.inedible_g, m.inedible_g) AS bones_g
                FROM trays t JOIN menu_items m ON m.id = t.menu_item_id
                WHERE {where} AND t.created_at >= ? AND t.created_at < ? {"AND " + REAL_ONLY if real_only else ""}""",
            (*params, since.isoformat(), until.isoformat())).fetchall()
        return [_avoidable(r["leftover_g"], r["bones_g"]) for r in rows]

    def mean(vals: list[float]) -> float | None:
        return sum(vals) / len(vals) if vals else None

    for c in changes:
        at = datetime.fromisoformat(c["changed_at"])
        lo, hi = at - timedelta(days=days), at + timedelta(days=days)
        # A small serving added alongside: judge the dish as a whole (standard + small servings).
        ids = tuple(i for i in (c["menu_item_id"], c["new_item_id"]) if i is not None)
        dish = f"t.menu_item_id IN ({','.join('?' * len(ids))})"
        if c["kind"] == "portion":
            # compare servings at the old size with servings at the new size, nothing in between
            b_vals = avg(dish + " AND t.portion_g = ?", (*ids, c["old_g"]), lo, at)
            a_vals = avg(dish + " AND t.portion_g = ?", (*ids, c["new_g"]), at, hi)
        else:
            b_vals, a_vals = avg(dish, ids, lo, at), avg(dish, ids, at, hi)
        before, after, n_before, n_after = mean(b_vals), mean(a_vals), len(b_vals), len(a_vals)
        if real_only and n_before == 0:
            continue  # e.g. the demo's simulated change: no real trays before it, so no check can ever come
        # comparison group: dishes with no portion change inside the same four weeks
        changed = sorted({i for i, when in all_changes if lo <= when < hi})
        marks = ",".join("?" * len(changed))
        cb_vals = avg(f"t.menu_item_id NOT IN ({marks})", tuple(changed), lo, at)
        ca_vals = avg(f"t.menu_item_id NOT IN ({marks})", tuple(changed), at, hi)
        ctrl_before, ctrl_after = mean(cb_vals), mean(ca_vals)
        net, interval = None, None
        if before and after is not None and ctrl_before and ctrl_after is not None:
            net = (after - before) / before - (ctrl_after - ctrl_before) / ctrl_before
            interval = _net_interval(b_vals, a_vals, cb_vals, ca_vals)
        out.append({
            "menu_item_id": c["menu_item_id"], "name": c["name"], "stall": c["stall"], "changed_at": c["changed_at"],
            "old_g": c["old_g"], "new_g": c["new_g"], "kind": c["kind"],
            "before_avg_waste_g": before, "after_avg_waste_g": after,
            "trays_before": n_before, "trays_after": n_after,
            # whole days of "after" so far: the dashboard waits for a few before showing a verdict
            "days_after": max(0.0, ((now or datetime.now()) - at).total_seconds() / 86400),
            "comparison_before_avg_waste_g": ctrl_before, "comparison_after_avg_waste_g": ctrl_after,
            "net_change_share": net,
            # 95% interval over trays; the dashboard calls a result only when it excludes zero
            "net_change_interval": interval,
        })
    return out


def _net_interval(before, after, ctrl_before, ctrl_after, draws: int = 1000, seed: int = 0):
    """Bootstrap the net change: resample the trays in each of the four groups with replacement."""
    rng = np.random.default_rng(seed)
    means = []
    for g in (before, after, ctrl_before, ctrl_after):
        a = np.asarray(g, float)
        means.append(a[rng.integers(0, len(a), size=(draws, len(a)))].mean(1))
    b, a, cb, ca = means
    ok = (b > 0) & (cb > 0)
    if ok.mean() < 0.95:
        return None
    net = (a[ok] - b[ok]) / b[ok] - (ca[ok] - cb[ok]) / cb[ok]
    lo, hi = np.percentile(net, [2.5, 97.5])
    return [float(lo), float(hi)]


def weekly_quota(conn: sqlite3.Connection, now: datetime | None = None) -> dict[int, int]:
    """Real (not simulated) trays per dish in the last 7 days up to now: the scan page's "12/30"."""
    since = ((now or datetime.now()) - timedelta(days=7)).isoformat(timespec="seconds")
    return {r[0]: r[1] for r in conn.execute(
        f"SELECT t.menu_item_id, COUNT(*) FROM trays t WHERE t.created_at >= ? AND {REAL_ONLY} GROUP BY t.menu_item_id",
        (since,))}


AFTER_CHANGE_DAYS = 14  # a changed dish is scanned more for the two weeks the "Did it work?" check reads
DAILY_TARGET = 20


def daily_target_today(conn: sqlite3.Connection, now: datetime | None = None) -> dict[int, int]:
    """Dishes picked for a pilot change ("watched", the before weeks) or whose serving changed in the last
    AFTER_CHANGE_DAYS days (the after weeks), with today's real scans of each: the scan page shows
    "x/20 today" for them instead of the weekly count."""
    now = now or datetime.now()
    since = (now - timedelta(days=AFTER_CHANGE_DAYS)).isoformat(timespec="seconds")
    today = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat(timespec="seconds")
    # both dishes of a small-serving change: "Did it work?" judges the standard and the small one together
    changed = [r[0] for r in conn.execute(
        "SELECT m.id FROM menu_items m WHERE m.archived = 0 AND (m.watch_since IS NOT NULL OR m.id IN ("
        " SELECT menu_item_id FROM portion_changes WHERE changed_at >= ?"
        " UNION SELECT new_item_id FROM portion_changes WHERE changed_at >= ? AND new_item_id IS NOT NULL))",
        (since, since))]
    counts = {r[0]: r[1] for r in conn.execute(
        f"SELECT t.menu_item_id, COUNT(*) FROM trays t WHERE t.created_at >= ? AND {REAL_ONLY} GROUP BY t.menu_item_id",
        (today,))}
    return {d: counts.get(d, 0) for d in changed}
