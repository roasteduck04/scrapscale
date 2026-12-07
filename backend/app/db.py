"""SQLite storage. Small enough for one canteen; swap for Postgres when it isn't."""

from __future__ import annotations

import sqlite3
from pathlib import Path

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
    notes           TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS trays_created ON trays(created_at);
CREATE INDEX IF NOT EXISTS trays_item ON trays(menu_item_id);

CREATE TABLE IF NOT EXISTS portion_changes (
    id              INTEGER PRIMARY KEY,
    menu_item_id    INTEGER NOT NULL REFERENCES menu_items(id),
    changed_at      TEXT NOT NULL,
    old_g           REAL NOT NULL,
    new_g           REAL NOT NULL
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn
