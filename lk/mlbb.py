"""mlbb.py - Mobile Legends: Bang Bang (MLBB) Elo, stats, daily picks & verification."""
from __future__ import annotations

import logging
import math
import os
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import httpx

log = logging.getLogger("mlbb")

INITIAL_ELO = 1500.0
K_BASE = 28.0
K_NEW_TEAM = 40.0
NEW_TEAM_GAMES = 10
MODEL_VERSION = "Elo Rating v1"
DEFAULT_TZ = "Asia/Phnom_Penh"

MLBB_SCHEMA = """
CREATE TABLE IF NOT EXISTS mlbb_teams (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL COLLATE NOCASE UNIQUE,
    elo            REAL NOT NULL DEFAULT 1500.0,
    highest_elo    REAL NOT NULL DEFAULT 1500.0,
    lowest_elo     REAL NOT NULL DEFAULT 1500.0,
    matches_played INTEGER NOT NULL DEFAULT 0,
    wins           INTEGER NOT NULL DEFAULT 0,
    losses         INTEGER NOT NULL DEFAULT 0,
    updated_at     INTEGER NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS mlbb_matches (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    match_uid    TEXT NOT NULL UNIQUE,
    tournament   TEXT NOT NULL DEFAULT '',
    format       TEXT NOT NULL DEFAULT 'BO3',
    team_a       TEXT NOT NULL,
    team_b       TEXT NOT NULL,
    winner       TEXT NOT NULL DEFAULT '',
    final_score  TEXT NOT NULL DEFAULT '',
    elo_a_before REAL,
    elo_b_before REAL,
    elo_a_after  REAL,
    elo_b_after  REAL,
    status       TEXT NOT NULL DEFAULT 'COMPLETED',
    scheduled_at INTEGER,
    played_at    INTEGER NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS mlbb_predictions (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    match_uid        TEXT NOT NULL UNIQUE,
    tournament       TEXT NOT NULL DEFAULT '',
    team_a           TEXT NOT NULL,
    team_b           TEXT NOT NULL,
    predicted_winner TEXT NOT NULL,
    win_prob         REAL NOT NULL,
    actual_winner    TEXT,
    status           TEXT NOT NULL DEFAULT 'Pending',
    model_version    TEXT NOT NULL DEFAULT 'Elo Rating v1',
    created_at       INTEGER NOT NULL DEFAULT (strftime('%s','now'))
);

CREATE TABLE IF NOT EXISTS mlbb_daily_picks (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    pick_date  TEXT NOT NULL,
    match_uid  TEXT NOT NULL,
    rank       INTEGER NOT NULL,
    notified   INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL DEFAULT (strftime('%s','now')),
    UNIQUE(pick_date, match_uid)
);

CREATE TABLE IF NOT EXISTS mlbb_settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

DEFAULT_SETTINGS = {
    "min_prob": "0.65",
    "pref_prob": "0.70",
    "min_games": "3",
    "max_picks": "10",
    "min_picks": "5",
    "notify_chat_id": "",
    "notify_hour": "8",
    "tz": DEFAULT_TZ,
}


@dataclass
class MlbbPrediction:
    match_uid: str
    team_a: str
    team_b: str
    elo_a: float
    elo_b: float
    games_a: int
    games_b: int
    prob_a: float
    prob_b: float
    predicted_winner: str
    elo_diff: float
    historical_matches: int
    confidence: str
    model_version: str = MODEL_VERSION
    live_note: str = ""


def _add_col_if_missing(conn: sqlite3.Connection, table: str, col: str, ddl: str) -> None:
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if col not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")


def init_mlbb_db(conn: sqlite3.Connection) -> None:
    """Create MLBB tables and safely migrate existing columns without data loss."""
    conn.executescript(MLBB_SCHEMA)
    _add_col_if_missing(conn, "mlbb_teams", "highest_elo", "REAL NOT NULL DEFAULT 1500.0")
    _add_col_if_missing(conn, "mlbb_teams", "lowest_elo", "REAL NOT NULL DEFAULT 1500.0")
    for col, ddl in [
        ("tournament", "TEXT NOT NULL DEFAULT ''"),
        ("format", "TEXT NOT NULL DEFAULT 'BO3'"),
        ("final_score", "TEXT NOT NULL DEFAULT ''"),
        ("elo_a_before", "REAL"),
        ("elo_b_before", "REAL"),
        ("elo_a_after", "REAL"),
        ("elo_b_after", "REAL"),
        ("status", "TEXT NOT NULL DEFAULT 'COMPLETED'"),
        ("scheduled_at", "INTEGER"),
    ]:
        _add_col_if_missing(conn, "mlbb_matches", col, ddl)
    _add_col_if_missing(conn, "mlbb_predictions", "tournament", "TEXT NOT NULL DEFAULT ''")
    for k, v in DEFAULT_SETTINGS.items():
        conn.execute("INSERT OR IGNORE INTO mlbb_settings (key, value) VALUES (?, ?)", (k, v))
    conn.commit()


def get_setting(conn: sqlite3.Connection, key: str) -> str:
    row = conn.execute("SELECT value FROM mlbb_settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else DEFAULT_SETTINGS.get(key, "")


def set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO mlbb_settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()


def _expected_win_prob(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 300.0))


def _k_factor(matches_played: int) -> float:
    return K_NEW_TEAM if matches_played < NEW_TEAM_GAMES else K_BASE


def get_or_create_mlbb_team(conn: sqlite3.Connection, name: str) -> sqlite3.Row:
    clean = " ".join(name.strip().split())
    row = conn.execute(
        "SELECT * FROM mlbb_teams WHERE name = ? COLLATE NOCASE", (clean,)
    ).fetchone()
    if row is not None:
        return row
    conn.execute(
        "INSERT INTO mlbb_teams (name, elo, highest_elo, lowest_elo) VALUES (?, ?, ?, ?)",
        (clean, INITIAL_ELO, INITIAL_ELO, INITIAL_ELO),
    )
    conn.commit()
    return conn.execute(
        "SELECT * FROM mlbb_teams WHERE name = ? COLLATE NOCASE", (clean,)
    ).fetchone()


def schedule_mlbb_match(
    conn: sqlite3.Connection,
    team_a: str,
    team_b: str,
    tournament: str = "",
    match_format: str = "BO3",
    scheduled_at: int | None = None,
    match_uid: str | None = None,
) -> str:
    """Add an upcoming MLBB match (idempotent by match_uid)."""
    a = get_or_create_mlbb_team(conn, team_a)
    b = get_or_create_mlbb_team(conn, team_b)
    uid = match_uid or f"sched-{uuid.uuid4().hex[:8]}"
    ts = scheduled_at or int(datetime.now(ZoneInfo(DEFAULT_TZ)).timestamp())
    conn.execute(
        """
        INSERT OR IGNORE INTO mlbb_matches
            (match_uid, tournament, format, team_a, team_b, status, scheduled_at, played_at)
        VALUES (?, ?, ?, ?, ?, 'UPCOMING', ?, ?)
        """,
        (uid, tournament.strip(), match_format.upper(), a["name"], b["name"], ts, ts),
    )
    conn.commit()
    return uid


def record_mlbb_match(
    conn: sqlite3.Connection,
    team_a: str,
    team_b: str,
    winner: str,
    match_uid: str | None = None,
    tournament: str = "",
    final_score: str = "",
) -> tuple[float, float, list[dict]]:
    """Record a completed MLBB match, update Elo once, and resolve pending predictions."""
    a = get_or_create_mlbb_team(conn, team_a)
    b = get_or_create_mlbb_team(conn, team_b)
    w_clean = " ".join(winner.strip().split()).lower()

    if w_clean == a["name"].lower():
        score_a = 1.0
        winner_name = a["name"]
    elif w_clean == b["name"].lower():
        score_a = 0.0
        winner_name = b["name"]
    else:
        raise ValueError(f"Winner '{winner}' must match '{a['name']}' or '{b['name']}'.")

    # Prevent duplicate Elo updates for the same match_uid
    if match_uid:
        existing = conn.execute(
            "SELECT status, elo_a_after, elo_b_after FROM mlbb_matches WHERE match_uid = ?",
            (match_uid,),
        ).fetchone()
        if existing and existing["status"] == "COMPLETED" and existing["elo_a_after"] is not None:
            return existing["elo_a_after"], existing["elo_b_after"], []

    elo_a_before, elo_b_before = a["elo"], b["elo"]
    exp_a = _expected_win_prob(elo_a_before, elo_b_before)
    new_elo_a = elo_a_before + _k_factor(a["matches_played"]) * (score_a - exp_a)
    new_elo_b = elo_b_before + _k_factor(b["matches_played"]) * ((1.0 - score_a) - (1.0 - exp_a))

    uid = match_uid or f"mlbb-{uuid.uuid4().hex[:10]}"
    conn.execute(
        """
        INSERT INTO mlbb_matches
            (match_uid, tournament, team_a, team_b, winner, final_score,
             elo_a_before, elo_b_before, elo_a_after, elo_b_after, status, played_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED', strftime('%s','now'))
        ON CONFLICT(match_uid) DO UPDATE SET
            winner = excluded.winner,
            final_score = CASE WHEN excluded.final_score != '' THEN excluded.final_score ELSE mlbb_matches.final_score END,
            elo_a_before = excluded.elo_a_before,
            elo_b_before = excluded.elo_b_before,
            elo_a_after = excluded.elo_a_after,
            elo_b_after = excluded.elo_b_after,
            status = 'COMPLETED',
            played_at = strftime('%s','now')
        """,
        (uid, tournament, a["name"], b["name"], winner_name, final_score,
         elo_a_before, elo_b_before, new_elo_a, new_elo_b),
    )

    conn.execute(
        """
        UPDATE mlbb_teams
        SET elo = ?, highest_elo = MAX(highest_elo, ?), lowest_elo = MIN(lowest_elo, ?),
            matches_played = matches_played + 1, wins = wins + ?, losses = losses + ?,
            updated_at = strftime('%s','now')
        WHERE id = ?
        """,
        (new_elo_a, new_elo_a, new_elo_a, 1 if score_a == 1.0 else 0, 0 if score_a == 1.0 else 1, a["id"]),
    )
    conn.execute(
        """
        UPDATE mlbb_teams
        SET elo = ?, highest_elo = MAX(highest_elo, ?), lowest_elo = MIN(lowest_elo, ?),
            matches_played = matches_played + 1, wins = wins + ?, losses = losses + ?,
            updated_at = strftime('%s','now')
        WHERE id = ?
        """,
        (new_elo_b, new_elo_b, new_elo_b, 0 if score_a == 1.0 else 1, 1 if score_a == 1.0 else 0, b["id"]),
    )

    pending = conn.execute(
        """
        SELECT id, match_uid, team_a, team_b, predicted_winner, win_prob
        FROM mlbb_predictions
        WHERE status = 'Pending'
          AND (match_uid = ?
               OR ((team_a = ? COLLATE NOCASE AND team_b = ? COLLATE NOCASE)
                OR (team_a = ? COLLATE NOCASE AND team_b = ? COLLATE NOCASE)))
        """,
        (uid, a["name"], b["name"], b["name"], a["name"]),
    ).fetchall()

    resolved: list[dict] = []
    for p in pending:
        status = "Correct" if p["predicted_winner"].lower() == winner_name.lower() else "Incorrect"
        conn.execute(
            "UPDATE mlbb_predictions SET actual_winner = ?, status = ? WHERE id = ?",
            (winner_name, status, p["id"]),
        )
        resolved.append({
            "team_a": p["team_a"],
            "team_b": p["team_b"],
            "predicted_winner": p["predicted_winner"],
            "actual_winner": winner_name,
            "status": status,
            "win_prob": p["win_prob"],
        })

    conn.commit()
    return new_elo_a, new_elo_b, resolved


def _parse_gold(val: str) -> float:
    s = val.strip().lower().replace(",", "")
    return float(s[:-1]) * 1000.0 if s.endswith("k") else float(s)


def _parse_time_minutes(val: str) -> float:
    s = val.strip()
    if ":" in s:
        p0, p1 = s.split(":", 1)
        return float(p0) + float(p1) / 60.0
    return float(s)


def _confidence_label(games_a: int, games_b: int) -> str:
    min_g = min(games_a, games_b)
    if min_g >= 15:
        return "High"
    if min_g >= 5:
        return "Moderate"
    return "Limited historical data"


def predict_mlbb(
    conn: sqlite3.Connection,
    team_a: str,
    team_b: str,
    live_params: dict[str, str] | None = None,
    save_prediction: bool = True,
    match_uid: str | None = None,
    tournament: str = "",
) -> MlbbPrediction:
    """Predict MLBB match win probability using Elo + win-rate form + optional live stats."""
    a = get_or_create_mlbb_team(conn, team_a)
    b = get_or_create_mlbb_team(conn, team_b)
    prob_a = _expected_win_prob(a["elo"], b["elo"])
    if a["matches_played"] > 0 and b["matches_played"] > 0:
        wr_a = a["wins"] / a["matches_played"]
        wr_b = b["wins"] / b["matches_played"]
        prob_a = max(0.05, min(0.95, prob_a + 0.15 * (wr_a - wr_b)))
    live_note = ""

    if live_params:
        minutes = _parse_time_minutes(live_params.get("time", "10:00"))
        gold_diff = _parse_gold(live_params.get("gold", "0"))
        kill_diff = 0.0
        if "kills" in live_params and "-" in live_params["kills"]:
            ka, kb = live_params["kills"].split("-", 1)
            kill_diff = float(ka) - float(kb)
        t_sec = max(60.0, minutes * 60.0)
        weight = 1.0 - math.exp(-t_sec / 480.0)
        p_clamped = max(1e-4, min(1.0 - 1e-4, prob_a))
        logit_prior = math.log(p_clamped / (1.0 - p_clamped))
        live_score = (gold_diff / 2500.0) + (kill_diff * 0.12)
        combined_logit = logit_prior * (1.0 - 0.5 * weight) + live_score * (1.0 + weight)
        prob_a = max(0.02, min(0.98, 1.0 / (1.0 + math.exp(-combined_logit))))
        live_note = f"Live @ {minutes:.1f}m | gold={gold_diff:+.0f} | kills={kill_diff:+.0f}"

    prob_b = 1.0 - prob_a
    predicted_winner = a["name"] if prob_a >= prob_b else b["name"]
    win_prob = max(prob_a, prob_b)
    uid = match_uid or f"pred-{uuid.uuid4().hex[:8]}"

    if save_prediction:
        conn.execute(
            """
            INSERT OR IGNORE INTO mlbb_predictions
                (match_uid, tournament, team_a, team_b, predicted_winner, win_prob, model_version)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (uid, tournament, a["name"], b["name"], predicted_winner, win_prob, MODEL_VERSION),
        )
        conn.commit()

    return MlbbPrediction(
        match_uid=uid,
        team_a=a["name"],
        team_b=b["name"],
        elo_a=a["elo"],
        elo_b=b["elo"],
        games_a=a["matches_played"],
        games_b=b["matches_played"],
        prob_a=prob_a,
        prob_b=prob_b,
        predicted_winner=predicted_winner,
        elo_diff=abs(a["elo"] - b["elo"]),
        historical_matches=a["matches_played"] + b["matches_played"],
        confidence=_confidence_label(a["matches_played"], b["matches_played"]),
        live_note=live_note,
    )


def get_team_recent_form(conn: sqlite3.Connection, team_name: str, limit: int = 20) -> list[str]:
    rows = conn.execute(
        """
        SELECT winner FROM mlbb_matches
        WHERE status = 'COMPLETED'
          AND (team_a = ? COLLATE NOCASE OR team_b = ? COLLATE NOCASE)
        ORDER BY played_at DESC, id DESC
        LIMIT ?
        """,
        (team_name, team_name, limit),
    ).fetchall()
    return ["W" if r["winner"].lower() == team_name.lower() else "L" for r in rows]


def _current_streak(form: list[str]) -> str:
    if not form:
        return "None"
    first = form[0]
    count = 0
    for f in form:
        if f == first:
            count += 1
        else:
            break
    return f"{count}{first}"


def get_head_to_head(conn: sqlite3.Connection, team_a: str, team_b: str) -> tuple[int, int, int]:
    rows = conn.execute(
        """
        SELECT winner FROM mlbb_matches
        WHERE status = 'COMPLETED'
          AND ((team_a = ? COLLATE NOCASE AND team_b = ? COLLATE NOCASE)
            OR (team_a = ? COLLATE NOCASE AND team_b = ? COLLATE NOCASE))
        """,
        (team_a, team_b, team_b, team_a),
    ).fetchall()
    wins_a = sum(1 for r in rows if r["winner"].lower() == team_a.lower())
    wins_b = sum(1 for r in rows if r["winner"].lower() == team_b.lower())
    return len(rows), wins_a, wins_b


def get_team_stats(conn: sqlite3.Connection, team_name: str) -> dict | None:
    row = conn.execute(
        "SELECT * FROM mlbb_teams WHERE name = ? COLLATE NOCASE", (team_name.strip(),)
    ).fetchone()
    if row is None:
        return None
    recent_20 = get_team_recent_form(conn, row["name"], 20)
    total = row["matches_played"]
    wr = (row["wins"] / total * 100.0) if total > 0 else 0.0
    return {
        "name": row["name"],
        "elo": row["elo"],
        "highest_elo": row["highest_elo"],
        "lowest_elo": row["lowest_elo"],
        "matches": total,
        "wins": row["wins"],
        "losses": row["losses"],
        "win_rate": wr,
        "streak": _current_streak(recent_20),
        "recent_5": recent_20[:5],
        "recent_10": recent_20[:10],
        "recent_20": recent_20,
    }


def list_mlbb_teams(conn: sqlite3.Connection, limit: int = 10) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT name, elo, matches_played, wins, losses FROM mlbb_teams ORDER BY elo DESC LIMIT ?",
        (limit,),
    ).fetchall()


def list_upcoming_matches(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT match_uid, tournament, format, team_a, team_b, scheduled_at
        FROM mlbb_matches
        WHERE status = 'UPCOMING'
        ORDER BY scheduled_at ASC, id ASC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def list_completed_matches(conn: sqlite3.Connection, limit: int = 10) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT match_uid, tournament, team_a, team_b, winner, final_score,
               datetime(played_at, 'unixepoch') AS played_date
        FROM mlbb_matches
        WHERE status = 'COMPLETED'
        ORDER BY played_at DESC, id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def select_daily_best_picks(conn: sqlite3.Connection, date_str: str) -> tuple[int, list[MlbbPrediction]]:
    """Select strongest upcoming matches meeting quality thresholds; never force weak picks."""
    min_prob = float(get_setting(conn, "min_prob"))
    min_games = int(get_setting(conn, "min_games"))
    max_picks = int(get_setting(conn, "max_picks"))

    upcoming = list_upcoming_matches(conn, limit=50)
    candidates: list[MlbbPrediction] = []
    for m in upcoming:
        pred = predict_mlbb(
            conn, m["team_a"], m["team_b"],
            save_prediction=True, match_uid=m["match_uid"], tournament=m["tournament"],
        )
        best_prob = max(pred.prob_a, pred.prob_b)
        if best_prob >= min_prob and min(pred.games_a, pred.games_b) >= min_games:
            candidates.append(pred)

    candidates.sort(key=lambda p: (max(p.prob_a, p.prob_b), p.elo_diff), reverse=True)
    selected = candidates[:max_picks]

    for idx, p in enumerate(selected, 1):
        conn.execute(
            "INSERT OR IGNORE INTO mlbb_daily_picks (pick_date, match_uid, rank) VALUES (?, ?, ?)",
            (date_str, p.match_uid, idx),
        )
    conn.commit()
    return len(upcoming), selected


def get_daily_report(conn: sqlite3.Connection, date_str: str) -> dict[str, float | int]:
    rows = conn.execute(
        """
        SELECT p.status
        FROM mlbb_daily_picks dp
        JOIN mlbb_predictions p ON p.match_uid = dp.match_uid
        WHERE dp.pick_date = ?
        """,
        (date_str,),
    ).fetchall()
    total = len(rows)
    correct = sum(1 for r in rows if r["status"] == "Correct")
    incorrect = sum(1 for r in rows if r["status"] == "Incorrect")
    pending = sum(1 for r in rows if r["status"] == "Pending")
    completed = correct + incorrect
    acc = (correct / completed * 100.0) if completed > 0 else 0.0
    return {
        "total": total,
        "completed": completed,
        "pending": pending,
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": acc,
    }


def get_prediction_history(conn: sqlite3.Connection, limit: int = 10) -> list[sqlite3.Row]:
    return conn.execute(
        """
        SELECT match_uid, team_a, team_b, predicted_winner, win_prob, actual_winner, status,
               datetime(created_at, 'unixepoch') AS created_date
        FROM mlbb_predictions
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()


def get_prediction_accuracy(conn: sqlite3.Connection) -> dict[str, float | int]:
    total = conn.execute("SELECT COUNT(*) FROM mlbb_predictions").fetchone()[0]
    correct = conn.execute("SELECT COUNT(*) FROM mlbb_predictions WHERE status = 'Correct'").fetchone()[0]
    incorrect = conn.execute("SELECT COUNT(*) FROM mlbb_predictions WHERE status = 'Incorrect'").fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM mlbb_predictions WHERE status = 'Pending'").fetchone()[0]
    resolved = correct + incorrect
    overall_acc = (correct / resolved * 100.0) if resolved > 0 else 0.0

    def _window_acc(days: int) -> float:
        row = conn.execute(
            """
            SELECT
                SUM(CASE WHEN status = 'Correct' THEN 1 ELSE 0 END) AS c,
                SUM(CASE WHEN status IN ('Correct', 'Incorrect') THEN 1 ELSE 0 END) AS r
            FROM mlbb_predictions
            WHERE created_at >= strftime('%s', 'now') - ?
            """,
            (days * 86400,),
        ).fetchone()
        c, r = row["c"] or 0, row["r"] or 0
        return (c / r * 100.0) if r > 0 else 0.0

    return {
        "total": total,
        "correct": correct,
        "incorrect": incorrect,
        "pending": pending,
        "overall": overall_acc,
        "acc_1d": _window_acc(1),
        "acc_7d": _window_acc(7),
        "acc_30d": _window_acc(30),
    }


def sync_pandascore_mlbb(conn: sqlite3.Connection) -> dict[str, int]:
    """Optional PandaScore MLBB sync if PANDASCORE_API_KEY is configured."""
    api_key = os.getenv("PANDASCORE_API_KEY", "").strip()
    if not api_key:
        return {"fetched": 0, "new": 0, "errors": 0}
    headers = {"Authorization": f"Bearer {api_key}"}
    fetched = new_cnt = errors = 0
    try:
        with httpx.Client(timeout=15.0, headers=headers) as client:
            r = client.get("https://api.pandascore.co/mlbb/matches/upcoming", params={"per_page": 20})
            if r.status_code == 200:
                for m in r.json():
                    fetched += 1
                    opps = m.get("opponents") or []
                    if len(opps) == 2:
                        ta = opps[0].get("opponent", {}).get("name", "")
                        tb = opps[1].get("opponent", {}).get("name", "")
                        if ta and tb:
                            uid = f"ps-{m['id']}"
                            schedule_mlbb_match(
                                conn, ta, tb,
                                tournament=(m.get("league") or {}).get("name", ""),
                                match_uid=uid,
                            )
                            new_cnt += 1
    except Exception:
        log.exception("PandaScore MLBB sync error")
        errors += 1
    return {"fetched": fetched, "new": new_cnt, "errors": errors}
