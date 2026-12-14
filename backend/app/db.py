"""SQLite storage. Small enough for one canteen; swap for Postgres when it isn't."""

from __future__ import annotations

import sqlite3
from pathlib import Path

# What was mostly left on the plate: one optional tap at the tray return. It turns "cut the portion"
# into specific advice ("offer less rice by default").
LEFTOVER_KINDS = ("rice", "noodles", "vegetables", "meat", "sides")  # sides: fries, sambal, soup...

SCHEMA = """
CREATE TABLE IF NOT EXISTS menu_items (
    id              INTEGER PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    stall           TEXT NOT NULL DEFAULT '',
    portion_g       REAL NOT NULL,          -- current standard serving, grams of food
    inedible_g      REAL NOT NULL DEFAULT 0 -- bones/shells normally left (not avoidable waste)
);

CREATE TABLE IF NOT EXISTS trays (
    id              INTEGER PRIMARY KEY,
    created_at      TEXT NOT NULL,          -- ISO 8601, local time
    menu_item_id    INTEGER REFERENCES menu_items(id),
    photo           TEXT,                   -- file name under the upload dir
    leftover_g      REAL NOT NULL,          -- estimated grams left on the plate
    portion_g       REAL NOT NULL,          -- serving size at the time (portions change)
    method          TEXT NOT NULL,          -- model | vision_llm | manual | simulated
    dish_method     TEXT NOT NULL DEFAULT 'manual',  -- how the dish was identified
    llm_leftover_g  REAL,                   -- vision-LLM estimate kept for comparison
    notes           TEXT NOT NULL DEFAULT '',
    mostly_left     TEXT,                   -- optional one-tap tag: rice | noodles | vegetables | meat | sides
    inedible_g      REAL                    -- the dish's bones/shells weight when scanned (NULL: use the menu's)
);
CREATE INDEX IF NOT EXISTS trays_created ON trays(created_at);
CREATE INDEX IF NOT EXISTS trays_item ON trays(menu_item_id);

CREATE TABLE IF NOT EXISTS portion_changes (
    id              INTEGER PRIMARY KEY,
    menu_item_id    INTEGER NOT NULL REFERENCES menu_items(id),
    changed_at      TEXT NOT NULL,
    old_g           REAL NOT NULL,
    new_g           REAL NOT NULL,
    kind            TEXT NOT NULL DEFAULT 'portion',  -- portion | small_option
    new_item_id     INTEGER REFERENCES menu_items(id)  -- the added small serving, for kind small_option
);

-- Site set-up made in the app (Setup page): the scale-check factor and the site's framing check.
-- These override PLATE_GRAMS_FACTOR / PLATE_FRAMING_HEAD.
CREATE TABLE IF NOT EXISTS site_settings (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # WAL: readers don't wait for a writer; busy_timeout: a second process waits instead of failing.
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.executescript(SCHEMA)
    # databases created before a column existed get it added
    added = {
        # model: which mass model read the tray, so its error band stays right after a model update
        # raw_g: the model's reading before the site's scale factor (so a new factor can be applied to
        # past readings); weighed_g: the kitchen scale's grams of food on the plate, for the scale check
        "trays": [("mostly_left", "TEXT"), ("inedible_g", "REAL"), ("model", "TEXT"), ("raw_g", "REAL"),
                  ("weighed_g", "REAL")],
        # archived: removed from the menu, kept so its trays and history still have a dish
        # plate_g: the empty plate or bowl the dish is served on, for the weighing box (kept on the server,
        # so every phone at the tray return uses the same value)
        "menu_items": [("archived", "INTEGER NOT NULL DEFAULT 0"), ("plate_g", "REAL"),
                       # plates_per_day: plates of the dish sold a day (optional), so savings can be
                       # shown for every plate sold, not only the sample staff scan
                       ("plates_per_day", "REAL"),
                       # watch_since: when the operator picked the dish for a pilot change; the scan
                       # page then asks for about 20 scans a day of it (the "before" weeks)
                       ("watch_since", "TEXT")],
        "portion_changes": [("kind", "TEXT NOT NULL DEFAULT 'portion'"),
                            ("new_item_id", "INTEGER REFERENCES menu_items(id)")],
    }
    for table, columns in added.items():
        have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in columns:
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    conn.commit()
    return conn
