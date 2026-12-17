"""draft.py - bounded Draft Adjustment from OpenDota /api/heroStats (cached in `heroes`).

Method (kept deliberately conservative so Elo stays the anchor):
  1. Per-hero pro win rate is shrunk toward 50% with a prior of PRIOR_STRENGTH games,
     so a hero with 3 games at 100% is NOT treated as strong.
  2. Hero edge = shrunk_wr - 0.5.   Team strength = mean hero edge.
  3. adj = MAX_ADJ * tanh((strength_a - strength_b) / SCALE)   -> always within ±MAX_ADJ.
  Positive adj favours Team A. Combine with elo_engine.combine_probs().
"""
from __future__ import annotations

import logging
import math
import re
import sqlite3
import time
from dataclasses import dataclass, field

from elo_engine import get_meta, opendota_get, set_meta

log = logging.getLogger(__name__)

HERO_CACHE_TTL = 12 * 3600
PRIOR_STRENGTH = 40.0   # pseudo-games at 50% win rate
MAX_ADJ = 0.06          # ±6% hard cap (tune between 0.03 and 0.08)
SCALE = 0.04            # 4 win-rate points of team edge ~= 76% of MAX_ADJ


@dataclass(frozen=True)
class HeroStat:
    hero_id: int
    name: str
    localized_name: str
    pro_pick: int
    pro_win: int
    pro_ban: int

    @property
    def shrunk_wr(self) -> float:
        return (self.pro_win + PRIOR_STRENGTH * 0.5) / (self.pro_pick + PRIOR_STRENGTH)

    @property
    def edge(self) -> float:
        return self.shrunk_wr - 0.5


@dataclass
class DraftResult:
    adj: float                      # probability points added to Team A (e.g. 0.021 = +2.1%)
    strength_a: float
    strength_b: float
    heroes_a: list[HeroStat]
    heroes_b: list[HeroStat]
    unresolved: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def describe(self, team_a: str = "A", team_b: str = "B") -> str:
        def fmt(hs: list[HeroStat]) -> str:
            return ", ".join(f"{h.localized_name} {h.shrunk_wr * 100:.1f}% ({h.pro_pick})" for h in hs)

        lines = [
            f"{team_a}: {fmt(self.heroes_a)}",
            f"{team_b}: {fmt(self.heroes_b)}",
            f"Draft adjustment / ការកែតម្រូវ Draft: {self.adj * 100:+.1f}% "
            f"({'→ ' + team_a if self.adj > 0 else '→ ' + team_b if self.adj < 0 else 'neutral'}, "
            f"cap ±{MAX_ADJ * 100:.0f}%)",
        ]
        if self.unresolved:
            lines.append("Unknown heroes / មិនស្គាល់វីរបុរស: " + ", ".join(self.unresolved))
        lines.extend(self.warnings)
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def refresh_hero_stats(conn: sqlite3.Connection, force: bool = False) -> int:
    """Fetch /heroStats into `heroes` (skipped while cache is fresh). Returns hero count."""
    count = conn.execute("SELECT COUNT(*) AS c FROM heroes").fetchone()["c"]
    last = float(get_meta(conn, "heroes_updated_at") or 0)
    if not force and count > 0 and time.time() - last < HERO_CACHE_TTL:
        return count
    try:
        data = opendota_get("/heroStats")
    except Exception:
        if count > 0:
            log.warning("heroStats refresh failed - using cached data")
            return count
        raise
    now = int(time.time())
    rows = [
        (h["id"], h.get("name", ""), h.get("localized_name", ""),
         int(h.get("pro_pick") or 0), int(h.get("pro_win") or 0), int(h.get("pro_ban") or 0), now)
        for h in data if isinstance(h, dict) and isinstance(h.get("id"), int)
    ]
    conn.executemany(
        """INSERT INTO heroes(hero_id, name, localized_name, pro_pick, pro_win, pro_ban, updated_at)
           VALUES(?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(hero_id) DO UPDATE SET name=excluded.name,
             localized_name=excluded.localized_name, pro_pick=excluded.pro_pick,
             pro_win=excluded.pro_win, pro_ban=excluded.pro_ban, updated_at=excluded.updated_at""",
        rows,
    )
    set_meta(conn, "heroes_updated_at", str(now))
    conn.commit()
    return len(rows)


def load_heroes(conn: sqlite3.Connection) -> list[HeroStat]:
    return [
        HeroStat(r["hero_id"], r["name"] or "", r["localized_name"] or "",
                 r["pro_pick"], r["pro_win"], r["pro_ban"])
        for r in conn.execute("SELECT * FROM heroes")
    ]


# --------------------------------------------------------------------------- #
# Parsing / resolving
# --------------------------------------------------------------------------- #
_VS = re.compile(r"\s+vs\.?\s+", re.I)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.casefold())


def parse_hero_list(text: str) -> list[str]:
    return [t.strip() for t in re.split(r"[,;]", text) if t.strip()]


def parse_hero_pair(text: str) -> tuple[list[str], list[str]]:
    """'Pudge, Lion, ... vs Axe, Juggernaut, ...' -> (list_a, list_b)."""
    parts = _VS.split(text.strip(), maxsplit=1)
    if len(parts) != 2:
        raise ValueError("Use: heroesA vs heroesB (comma separated) / ប្រើទម្រង់: វីរបុរស A vs វីរបុរស B")
    return parse_hero_list(parts[0]), parse_hero_list(parts[1])


def resolve_heroes(heroes: list[HeroStat], tokens: list[str]) -> tuple[list[HeroStat], list[str]]:
    by_id = {h.hero_id: h for h in heroes}
    by_norm: dict[str, HeroStat] = {}
    for h in heroes:
        by_norm[_norm(h.localized_name)] = h
        by_norm[_norm(h.name.replace("npc_dota_hero_", ""))] = h
    found: list[HeroStat] = []
    missing: list[str] = []
    for tok in tokens:
        hero: HeroStat | None = None
        if tok.isdigit():
            hero = by_id.get(int(tok))
        else:
            n = _norm(tok)
            hero = by_norm.get(n)
            if hero is None and len(n) >= 3:
                subs = {h.hero_id: h for k, h in by_norm.items() if n in k}
                if len(subs) == 1:
                    hero = next(iter(subs.values()))
        (found if hero else missing).append(hero or tok)  # type: ignore[arg-type]
    return found, missing


# --------------------------------------------------------------------------- #
# Adjustment
# --------------------------------------------------------------------------- #
def _team_strength(heroes: list[HeroStat]) -> float:
    return sum(h.edge for h in heroes) / len(heroes) if heroes else 0.0


def draft_adjustment(
    heroes_a: list[HeroStat],
    heroes_b: list[HeroStat],
    *,
    max_adj: float = MAX_ADJ,
    scale: float = SCALE,
) -> DraftResult:
    warnings: list[str] = []
    if not heroes_a or not heroes_b:
        return DraftResult(0.0, 0.0, 0.0, heroes_a, heroes_b,
                           warnings=["Need at least 1 hero per team - draft ignored."])
    for label, hs in (("A", heroes_a), ("B", heroes_b)):
        if len(hs) != 5:
            warnings.append(f"Team {label} has {len(hs)}/5 heroes - adjustment is less reliable.")
    sa, sb = _team_strength(heroes_a), _team_strength(heroes_b)
    adj = max_adj * math.tanh((sa - sb) / scale)
    return DraftResult(adj, sa, sb, heroes_a, heroes_b, warnings=warnings)


def compute_draft(
    conn: sqlite3.Connection, names_a: list[str], names_b: list[str], *, max_adj: float = MAX_ADJ
) -> DraftResult:
    """Refresh cache if stale, resolve hero names/ids, return DraftResult."""
    refresh_hero_stats(conn)
    heroes = load_heroes(conn)
    ha, miss_a = resolve_heroes(heroes, names_a)
    hb, miss_b = resolve_heroes(heroes, names_b)
    result = draft_adjustment(ha, hb, max_adj=max_adj)
    result.unresolved = miss_a + miss_b
    return result
