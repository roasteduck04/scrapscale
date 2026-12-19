"""Load a Singapore canteen menu and, optionally, SIMULATED tray history for the dashboard demo.

Usage (repo root):  python -m backend.app.seed [--simulate] [--days 28] [--reset]

Simulated trays are stored with method = 'simulated' and the dashboard labels them as such.
They exist only so the dashboard has something to show before real trays are collected; they are
not measurements. The simulation includes one portion change (chicken rice, less rice on day 15)
so the before/after view has an example.
"""

import argparse
import random
from datetime import datetime, timedelta

from . import db
from .config import Settings

# name, stall, standard serving (g of food), inedible part normally left (g)
MENU = [
    ("Chicken rice", "Chicken Rice", 380, 15),
    ("Economy rice (2 veg 1 meat)", "Economy Rice", 450, 0),
    ("Nasi lemak", "Malay Food", 400, 10),
    ("Fried rice", "Chinese Wok", 380, 0),
    ("Mee goreng", "Indian Muslim", 350, 0),
    ("Laksa", "Noodles", 500, 0),
    ("Char kway teow", "Noodles", 350, 0),
    ("Mala xiang guo", "Mala", 450, 0),
    ("Chicken chop with fries", "Western", 400, 0),
    ("Yong tau foo", "Yong Tau Foo", 420, 0),
]

# Simulation only: (popularity weight, mean share of the serving left). Rice-heavy dishes and big
# Western portions are left more often, in line with common reports on canteen plate waste.
PROFILE = {
    "Chicken rice": (1.6, 0.22),
    "Economy rice (2 veg 1 meat)": (1.8, 0.18),
    "Nasi lemak": (1.0, 0.21),
    "Fried rice": (0.9, 0.12),
    "Mee goreng": (0.8, 0.10),
    "Laksa": (0.7, 0.14),
    "Char kway teow": (0.7, 0.09),
    "Mala xiang guo": (1.1, 0.08),
    "Chicken chop with fries": (0.9, 0.26),
    "Yong tau foo": (0.8, 0.07),
}
# Simulation only: what is mostly left on a plate of each dish, when staff tag it (they tap a tag on
# TAG_RATE of plates with real leftovers).
LEFT_MIX = {
    "Chicken rice": {"rice": 0.7, "meat": 0.1, "vegetables": 0.1, "sides": 0.1},
    "Economy rice (2 veg 1 meat)": {"rice": 0.55, "vegetables": 0.3, "meat": 0.1, "sides": 0.05},
    "Nasi lemak": {"rice": 0.6, "sides": 0.25, "meat": 0.1, "vegetables": 0.05},
    "Fried rice": {"rice": 0.8, "sides": 0.2},
    "Mee goreng": {"noodles": 0.75, "sides": 0.25},
    "Laksa": {"noodles": 0.6, "sides": 0.4},
    "Char kway teow": {"noodles": 0.8, "sides": 0.2},
    "Mala xiang guo": {"vegetables": 0.45, "meat": 0.25, "noodles": 0.2, "sides": 0.1},
    "Chicken chop with fries": {"sides": 0.55, "vegetables": 0.3, "meat": 0.15},
    "Yong tau foo": {"vegetables": 0.5, "noodles": 0.3, "sides": 0.2},
}
TAG_RATE = 0.6
# Simulation only: dishes served as one fixed scoop that is simply too big for most diners, so nearly
# everyone leaves a similar amount (appetite varies around the mean, sd APPETITE_SD_G). Other dishes'
# leftovers are all-or-nothing (some finish, some leave half), which a smaller serving helps far less.
FIXED_SCOOP = {"Chicken rice", "Economy rice (2 veg 1 meat)", "Nasi lemak"}
APPETITE_SD_G = 45
# Simulation only: the demo canteen sells about this many plates a day, split by PROFILE popularity, and its
# food costs this much (S$/kg, an example): the README's 1,000-plate canteen
DEMO_PLATES_PER_DAY = 1000
DEMO_FOOD_COST = 4.0
STANDARD_G = {name: portion for name, _, portion, _ in MENU}
CHANGE_DISH, CHANGE_DAY, CHANGE_TO_G = "Chicken rice", 15, 330
PORTION_EFFECT = 0.3   # extra grams eaten per extra gram served
DRIFT = 0.08           # other dishes' waste falls 8% over the period for reasons unrelated to portions


def planted_effect(draws: int = 200_000, seed: int = 0) -> float:
    """The effect built into the simulation: relative change in avoidable waste per tray of CHANGE_DISH
    from its old to its new serving, with no drift. The dashboard's net-change check should recover it."""
    rng = random.Random(seed)
    old = MENU[0][2]
    share_left = PROFILE[CHANGE_DISH][1]

    def mean_waste(portion):
        return sum(max(0.0, portion - max(0.0, rng.gauss(old * (1 - share_left) + PORTION_EFFECT * (portion - old),
                                                          APPETITE_SD_G)))
                   for _ in range(draws)) / draws

    return mean_waste(CHANGE_TO_G) / mean_waste(old) - 1


def seed_menu(conn):
    """Add the starter menu to an empty menu only: once a canteen has edited or removed dishes, a restart
    mustn't bring the starter dishes back."""
    if conn.execute("SELECT COUNT(*) FROM menu_items").fetchone()[0]:
        return
    for name, stall, portion, inedible in MENU:
        conn.execute("INSERT OR IGNORE INTO menu_items (name, stall, portion_g, inedible_g) VALUES (?, ?, ?, ?)",
                     (name, stall, portion, inedible))
    conn.commit()


def simulate(conn, days: int, seed: int = 7, end: datetime | None = None):
    """Add `days` days of SIMULATED trays up to `end` (default now), stored with method 'simulated'.

    Per dish: popularity and typical share left (PROFILE), what is mostly left (LEFT_MIX), lunch and
    dinner peaks, fewer trays at weekends. Built in, so the dashboard's checks have something to find:
    one portion change (CHANGE_DISH on CHANGE_DAY, whose true effect is planted_effect()) and a
    canteen-wide drift (DRIFT) that the before/after check must not credit to it. Fixed seed: the same
    end date gives the same history."""
    rng = random.Random(seed)
    items = {r["name"]: r for r in conn.execute("SELECT * FROM menu_items")}
    names = [n for n in PROFILE if n in items]
    weights = [PROFILE[n][0] for n in names]
    # history runs up to now: trays later today would sit in the future and look like real "after" data
    cutoff = end or datetime.now()
    end = cutoff.replace(hour=0, minute=0, second=0, microsecond=0)
    # `days` full days before today, plus today up to now, so any 28-day view is full at any hour
    start = end - timedelta(days=days)
    change_at = start + timedelta(days=CHANGE_DAY - 1, hours=6)

    rows = []
    for day in range(days + 1):
        date = start + timedelta(days=day)
        weekend = date.weekday() >= 5
        n = int(rng.gauss(60 if weekend else 160, 12))
        for _ in range(max(0, n)):
            name = rng.choices(names, weights)[0]
            item = items[name]
            # lunch and dinner peaks
            hour = rng.choice([11, 12, 12, 12, 13, 13, 17, 18, 18, 19])
            ts = date + timedelta(hours=hour, minutes=rng.randrange(60), seconds=rng.randrange(60))
            portion = item["portion_g"]
            if name == CHANGE_DISH:
                portion = MENU[0][2] if ts < change_at else CHANGE_TO_G
            # People eat roughly what they want, but a bit more of a bigger serving (the portion-size
            # effect), so a smaller serving removes most, not all, of the leftovers.
            standard = STANDARD_G[name]
            appetite = (rng.gauss(standard * (1 - PROFILE[name][1]) + PORTION_EFFECT * (portion - standard),
                                  APPETITE_SD_G)
                        if name in FIXED_SCOOP else None)
            # A mild canteen-wide drift (e.g. exam weeks), so the before/after check has to compare
            # against unchanged dishes rather than credit the portion change with everything.
            drift = 1 - DRIFT * day / max(1, days - 1)
            if appetite is not None:
                left = max(0.0, portion - max(0.0, appetite)) * drift + item["inedible_g"]
            else:
                share = min(1.0, max(0.0, rng.betavariate(1.2, 1.2 / PROFILE[name][1] - 1.2)))
                left = share * drift * portion + item["inedible_g"] * rng.random()
            tag = None
            if left - item["inedible_g"] > 20 and rng.random() < TAG_RATE:
                mix = LEFT_MIX[name]
                tag = rng.choices(list(mix), list(mix.values()))[0]
            if ts > cutoff:
                continue  # drawn anyway, so the random stream (and the demo numbers) stay the same
            rows.append((ts.isoformat(timespec="seconds"), item["id"], None, round(left, 1), portion, "simulated",
                         "simulated", None, "simulated demo data", tag, item["inedible_g"]))
    conn.executemany(
        """INSERT INTO trays (created_at, menu_item_id, photo, leftover_g, portion_g, method, dish_method,
                              llm_leftover_g, notes, mostly_left, inedible_g)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)
    item = items[CHANGE_DISH]
    conn.execute("INSERT INTO portion_changes (menu_item_id, changed_at, old_g, new_g) VALUES (?, ?, ?, ?)",
                 (item["id"], change_at.isoformat(timespec="seconds"), MENU[0][2], CHANGE_TO_G))
    conn.execute("UPDATE menu_items SET portion_g = ? WHERE id = ?", (CHANGE_TO_G, item["id"]))
    conn.commit()
    return len(rows)


def real_trays(conn) -> int:
    return conn.execute("SELECT COUNT(*) FROM trays WHERE method != 'simulated'").fetchone()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="add simulated tray history (labelled as such)")
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--reset", action="store_true", help="delete ALL trays, portion changes and menu first")
    ap.add_argument("--force", action="store_true", help="allow --reset to delete real (not simulated) trays")
    args = ap.parse_args()

    conn = db.connect(Settings().db_path)
    if args.reset:
        if not args.force and real_trays(conn):
            # The demo image resets on every start; a canteen that forgot PLATE_DEMO=0 must not lose its data.
            raise SystemExit(f"refusing --reset: the database holds {real_trays(conn)} real trays "
                             "(set PLATE_DEMO=0 for a real canteen, or add --force)")
        conn.executescript("DELETE FROM trays; DELETE FROM portion_changes; DELETE FROM menu_items;")
    seed_menu(conn)
    print(f"menu: {conn.execute('SELECT COUNT(*) FROM menu_items').fetchone()[0]} dishes")
    if args.simulate:
        if conn.execute("SELECT COUNT(*) FROM trays WHERE method = 'simulated'").fetchone()[0]:
            print("simulated trays already present; use --reset to regenerate")
        else:
            print(f"added {simulate(conn, args.days)} simulated trays over {args.days} days")
            # demo only: every dish's plates sold a day (as if from the till) and a food cost, so the dashboard
            # shows the canteen-wide saving in kg and S$ next to the scanned one
            total = sum(w for w, _ in PROFILE.values())
            for name, (w, _) in PROFILE.items():
                conn.execute("UPDATE menu_items SET plates_per_day = ? WHERE name = ?",
                             (round(DEMO_PLATES_PER_DAY * w / total, -1), name))
            conn.execute("INSERT INTO site_settings (key, value) VALUES ('food_cost_per_kg', ?) "
                         "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (repr(DEMO_FOOD_COST),))
            conn.commit()


if __name__ == "__main__":
    main()
