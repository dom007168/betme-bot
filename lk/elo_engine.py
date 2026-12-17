"""elo_engine.py - SQLite schema, Elo maths, OpenDota sync and Elo prediction.

Tables: teams, matches, predictions (+ heroes, meta used by draft.py).
All DB functions take an open sqlite3.Connection; nothing here is async.
"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

import httpx

log = logging.getLogger(__name__)

DB_PATH = os.getenv("DOTA_DB_PATH", "dota_bot.db")
OPENDOTA_BASE = "https://api.opendota.com/api"
OPENDOTA_API_KEY = os.getenv("OPENDOTA_API_KEY")  # optional, raises rate limit

INITIAL_ELO = 1500.0
K_BASE = 28.0          # normal K-factor
K_NEW_TEAM = 40.0      # faster learning for teams with few games
NEW_TEAM_GAMES = 10
PROB_FLOOR, PROB_CEIL = 0.02, 0.98

SCHEMA = """
CREATE TABLE IF NOT EXISTS teams (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL UNIQUE COLLATE NOCASE,
    elo             REAL NOT NULL DEFAULT 1500,
    matches_played  INTEGER NOT NULL DEFAULT 0,
    updated_at      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS matches (
    match_id            INTEGER PRIMARY KEY,
    start_time          INTEGER NOT NULL,
    radiant_team_id     INTEGER NOT NULL REFERENCES teams(id),
    dire_team_id        INTEGER NOT NULL REFERENCES teams(id),
    radiant_win         INTEGER NOT NULL,
    league_name         TEXT,
    radiant_elo_before  REAL,
    dire_elo_before     REAL,
    radiant_elo_after   REAL,
    dire_elo_after      REAL
);
CREATE INDEX IF NOT EXISTS idx_matches_start ON matches(start_time);
CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  INTEGER NOT NULL,
    chat_id     INTEGER,
    team_a      TEXT NOT NULL,
    team_b      TEXT NOT NULL,
    elo_a       REAL,
    elo_b       REAL,
    elo_prob_a  REAL,
    draft_adj   REAL,
    prob_a      REAL,
    prob_b      REAL,
    note        TEXT
);
CREATE TABLE IF NOT EXISTS heroes (
    hero_id         INTEGER PRIMARY KEY,
    name            TEXT,
    localized_name  TEXT,
    pro_pick        INTEGER NOT NULL DEFAULT 0,
    pro_win         INTEGER NOT NULL DEFAULT 0,
    pro_ban         INTEGER NOT NULL DEFAULT 0,
    updated_at      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


# --------------------------------------------------------------------------- #
# DB helpers
# --------------------------------------------------------------------------- #
def connect(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    conn.commit()


def get_meta(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


# --------------------------------------------------------------------------- #
# Elo
# --------------------------------------------------------------------------- #
def expected_win_prob(elo_a: float, elo_b: float) -> float:
    """Classic Elo: probability that A beats B."""
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def combine_probs(elo_prob_a: float, draft_adj: float = 0.0) -> tuple[float, float]:
    """Add a (bounded) draft adjustment to Elo prob; returns (prob_a, prob_b) summing to 1."""
    prob_a = min(PROB_CEIL, max(PROB_FLOOR, elo_prob_a + draft_adj))
    return prob_a, 1.0 - prob_a


def get_or_create_team(conn: sqlite3.Connection, name: str) -> sqlite3.Row:
    name = name.strip()
    row = conn.execute(
        "SELECT * FROM teams WHERE name = ? COLLATE NOCASE", (name,)
    ).fetchone()
    if row:
        return row
    conn.execute(
        "INSERT INTO teams(name, elo, matches_played, updated_at) VALUES(?, ?, 0, ?)",
        (name, INITIAL_ELO, int(time.time())),
    )
    return conn.execute(
        "SELECT * FROM teams WHERE name = ? COLLATE NOCASE", (name,)
    ).fetchone()


def _k_factor(matches_played: int) -> float:
    return K_NEW_TEAM if matches_played < NEW_TEAM_GAMES else K_BASE


def apply_match_elo(
    conn: sqlite3.Connection,
    match_id: int,
    start_time: int,
    radiant_name: str,
    dire_name: str,
    radiant_win: bool,
    league_name: str | None = None,
) -> bool:
    """Apply one match to the Elo table. Returns False if skipped (already stored / invalid).

    Does NOT commit - the caller (sync) commits once per batch.
    """
    if conn.execute("SELECT 1 FROM matches WHERE match_id = ?", (match_id,)).fetchone():
        return False
    if radiant_name.strip().casefold() == dire_name.strip().casefold():
        return False

    rad = get_or_create_team(conn, radiant_name)
    dire = get_or_create_team(conn, dire_name)

    exp_rad = expected_win_prob(rad["elo"], dire["elo"])
    score_rad = 1.0 if radiant_win else 0.0
    new_rad = rad["elo"] + _k_factor(rad["matches_played"]) * (score_rad - exp_rad)
    new_dire = dire["elo"] - _k_factor(dire["matches_played"]) * (score_rad - exp_rad)

    now = int(time.time())
    conn.execute(
        "UPDATE teams SET elo = ?, matches_played = matches_played + 1, updated_at = ? WHERE id = ?",
        (new_rad, now, rad["id"]),
    )
    conn.execute(
        "UPDATE teams SET elo = ?, matches_played = matches_played + 1, updated_at = ? WHERE id = ?",
        (new_dire, now, dire["id"]),
    )
    conn.execute(
        """INSERT INTO matches(match_id, start_time, radiant_team_id, dire_team_id, radiant_win,
                               league_name, radiant_elo_before, dire_elo_before,
                               radiant_elo_after, dire_elo_after)
           VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (match_id, start_time, rad["id"], dire["id"], int(radiant_win), league_name,
         rad["elo"], dire["elo"], new_rad, new_dire),
    )
    return True


# --------------------------------------------------------------------------- #
# OpenDota sync
# --------------------------------------------------------------------------- #
class SyncError(RuntimeError):
    pass


def opendota_get(path: str, params: dict[str, Any] | None = None, retries: int = 3) -> Any:
    params = dict(params or {})
    if OPENDOTA_API_KEY:
        params["api_key"] = OPENDOTA_API_KEY
    url = f"{OPENDOTA_BASE}{path}"
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = httpx.get(url, params=params, timeout=25.0)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            last = exc
            log.warning("OpenDota %s failed (attempt %d/%d): %s", path, attempt, retries, exc)
            time.sleep(2 * attempt)
    raise SyncError(f"OpenDota request failed: {path}: {last}")


def is_valid_pro_match(m: Any) -> bool:
    return (
        isinstance(m, dict)
        and isinstance(m.get("match_id"), int)
        and isinstance(m.get("radiant_win"), bool)
        and isinstance(m.get("radiant_name"), str) and m["radiant_name"].strip() != ""
        and isinstance(m.get("dire_name"), str) and m["dire_name"].strip() != ""
        and isinstance(m.get("start_time"), int)
    )


def sync_pro_matches(conn: sqlite3.Connection, pages: int = 1) -> dict[str, int]:
    """Fetch /proMatches (100 per page, newest first), then apply oldest -> newest."""
    raw: list[dict[str, Any]] = []
    params: dict[str, Any] = {}
    for page in range(max(1, pages)):
        try:
            batch = opendota_get("/proMatches", params)
        except SyncError:
            if raw:  # keep what we already have
                break
            raise
        if not isinstance(batch, list) or not batch:
            break
        raw.extend(m for m in batch if isinstance(m, dict))
        ids = [m["match_id"] for m in batch if isinstance(m.get("match_id"), int)]
        if not ids:
            break
        params = {"less_than_match_id": min(ids)}
        if page < pages - 1:
            time.sleep(1.1)  # stay under the free-tier rate limit

    unique = {m["match_id"]: m for m in raw if is_valid_pro_match(m)}
    valid = sorted(unique.values(), key=lambda m: (m["start_time"], m["match_id"]))

    applied = 0
    try:
        for m in valid:
            if apply_match_elo(
                conn, m["match_id"], m["start_time"], m["radiant_name"], m["dire_name"],
                m["radiant_win"], m.get("league_name"),
            ):
                applied += 1
        set_meta(conn, "last_sync_at", str(int(time.time())))
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    result = {"fetched": len(raw), "valid": len(valid), "applied": applied,
              "skipped": len(valid) - applied}
    log.info("sync_pro_matches: %s", result)
    return result


# --------------------------------------------------------------------------- #
# Team lookup + Elo prediction
# --------------------------------------------------------------------------- #
class TeamNotFound(ValueError):
    pass


def find_team(conn: sqlite3.Connection, query: str) -> tuple[sqlite3.Row | None, list[str]]:
    """Case-insensitive exact match first, then substring (most-played team wins)."""
    q = query.strip().casefold()
    if not q:
        return None, []
    rows = conn.execute("SELECT * FROM teams").fetchall()
    for r in rows:
        if r["name"].casefold() == q:
            return r, []
    cands = [r for r in rows if q in r["name"].casefold()]
    if not cands:
        return None, []
    cands.sort(key=lambda r: (-r["matches_played"], len(r["name"])))
    return cands[0], [r["name"] for r in cands[1:4]]


def confidence_note(games_a: int, games_b: int) -> tuple[str, str]:
    n = min(games_a, games_b)
    if n < 5:
        return "very low", ("ទិន្នន័យតិចណាស់ / Very little data - treat as a rough guess "
                            "(ប្រើជាការប៉ាន់ស្មានប៉ុណ្ណោះ).")
    if n < 15:
        return "low", "ទិន្នន័យតិច / Limited data - Elo may still move a lot."
    if n < 40:
        return "medium", "ទិន្នន័យមធ្យម / Moderate data - reasonably stable Elo."
    return "high", "ទិន្នន័យគ្រប់គ្រាន់ / Good sample size - Elo is fairly reliable."


@dataclass
class Prediction:
    team_a: str
    team_b: str
    elo_a: float
    elo_b: float
    games_a: int
    games_b: int
    elo_prob_a: float
    draft_adj: float
    prob_a: float
    prob_b: float
    confidence: str
    confidence_text: str
    alternatives_a: list[str]
    alternatives_b: list[str]


def predict_match(
    conn: sqlite3.Connection,
    query_a: str,
    query_b: str,
    *,
    draft_adj: float = 0.0,
    note: str = "",
    chat_id: int | None = None,
    log_it: bool = True,
) -> Prediction:
    a, alt_a = find_team(conn, query_a)
    b, alt_b = find_team(conn, query_b)
    if a is None:
        raise TeamNotFound(f"Team not found / រកមិនឃើញក្រុម: {query_a!r}")
    if b is None:
        raise TeamNotFound(f"Team not found / រកមិនឃើញក្រុម: {query_b!r}")
    if a["id"] == b["id"]:
        raise ValueError("Pick two different teams / សូមជ្រើសរើសក្រុមពីរផ្សេងគ្នា")

    elo_prob_a = expected_win_prob(a["elo"], b["elo"])
    prob_a, prob_b = combine_probs(elo_prob_a, draft_adj)
    level, text = confidence_note(a["matches_played"], b["matches_played"])

    if log_it:
        conn.execute(
            """INSERT INTO predictions(created_at, chat_id, team_a, team_b, elo_a, elo_b,
                                       elo_prob_a, draft_adj, prob_a, prob_b, note)
               VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (int(time.time()), chat_id, a["name"], b["name"], a["elo"], b["elo"],
             elo_prob_a, draft_adj, prob_a, prob_b, note or f"confidence={level}"),
        )
        conn.commit()

    return Prediction(a["name"], b["name"], a["elo"], b["elo"], a["matches_played"],
                      b["matches_played"], elo_prob_a, draft_adj, prob_a, prob_b,
                      level, text, alt_a, alt_b)
