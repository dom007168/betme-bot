"""live.py - in-game win probability on top of the pre-match Elo probability.

Everything is expressed from Team A's point of view:
  * team_a_nw_lead > 0  means Team A is ahead in net worth.
  * team_a_side is 'radiant' or 'dire'.

Model (log-odds space, smooth and bounded):
  total_logit = prior_weight * logit(Elo + decayed draft adj)
              + side bias (fades with time)
              + NW_GAIN   * (nw_lead / estimated team net worth) * w(t)
              + KILL_GAIN * tanh(kill_diff / (8 + 0.6 * minutes)) * w(t)
  w(t) = 1 - exp(-t / TAU)   -> signals count little early, more later.
  Final logit is soft-capped (tanh) so output never exceeds `max_prob` (default 95%).

All constants are heuristics - calibrate them against real historical snapshots if you can.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

TAU = 720.0          # seconds; how fast live signals gain weight
DRAFT_TAU = 1800.0   # seconds; draft edge decays as the game develops
NW_GAIN = 8.0
KILL_GAIN = 0.5
SIDE_BIAS = 0.03     # tiny logit bias for Radiant (patch dependent)
PRIOR_FADE = 0.5     # pre-match prior loses at most half its weight late game


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def team_networth_estimate(minutes: float) -> float:
    """Rough average total net worth of ONE team at a given minute (used to normalise leads)."""
    m = max(0.0, minutes)
    return 4000.0 + 2000.0 * min(m, 40.0) + 1200.0 * max(0.0, m - 40.0)


@dataclass(frozen=True)
class LiveSnapshot:
    game_time_sec: int
    team_a_kills: int
    team_b_kills: int
    team_a_nw_lead: int                  # positive = Team A ahead
    team_a_side: str = "radiant"         # 'radiant' | 'dire'
    team_a_heroes: tuple[str, ...] = ()  # optional, informational
    team_b_heroes: tuple[str, ...] = ()


@dataclass
class Driver:
    label: str
    effect_pp: float   # percentage-point effect on Team A's live probability
    detail: str


@dataclass
class LiveAnalysis:
    team_a: str
    team_b: str
    pre_match_prob_a: float
    live_prob_a: float
    drivers: list[Driver]
    volatility: str
    prob_low: float
    prob_high: float
    draft_timing_note: str
    warnings: list[str] = field(default_factory=list)

    @property
    def live_prob_b(self) -> float:
        return 1.0 - self.live_prob_a

    def to_dict(self) -> dict:
        return {
            "pre_match_elo_prob_a_pct": round(self.pre_match_prob_a * 100, 1),
            "live_adjusted_prob_a_pct": round(self.live_prob_a * 100, 1),
            "live_adjusted_prob_b_pct": round(self.live_prob_b * 100, 1),
            "range_a_pct": [round(self.prob_low * 100, 1), round(self.prob_high * 100, 1)],
            "key_drivers": [{"label": d.label, "effect_pp": round(d.effect_pp, 1), "detail": d.detail}
                            for d in self.drivers],
            "draft_timing": self.draft_timing_note,
            "volatility": self.volatility,
            "warnings": self.warnings,
        }

    def to_text(self) -> str:
        a, b = self.team_a, self.team_b
        lines = [
            f"📊 Live Analysis / វិភាគក្នុងហ្គេម: {a} vs {b}",
            f"Pre-Match Elo / មុនប្រកួត: {a} {self.pre_match_prob_a * 100:.1f}% | "
            f"{b} {(1 - self.pre_match_prob_a) * 100:.1f}%",
            f"Live Adjusted / បន្តផ្ទាល់: {a} {self.live_prob_a * 100:.1f}% | "
            f"{b} {self.live_prob_b * 100:.1f}%",
            f"Plausible range / ជួរសមហេតុផល ({a}): {self.prob_low * 100:.0f}% - {self.prob_high * 100:.0f}%",
            "",
            "Key Drivers / កត្តាសំខាន់ៗ:",
        ]
        for d in self.drivers:
            lines.append(f"• {d.label}: {d.effect_pp:+.1f} pp ({d.detail})")
        lines.append(f"• Draft timing: {self.draft_timing_note}")
        lines.append("")
        lines.append(f"⚠️ Volatility / ភាពប្រែប្រួល: {self.volatility}")
        lines.extend(f"  - {w}" for w in self.warnings)
        return "\n".join(lines)


def _squash(x: float, max_prob: float) -> float:
    lmax = logit(max_prob)
    return lmax * math.tanh(x / lmax)


def analyze_live(
    pre_match_prob_a: float,
    snap: LiveSnapshot,
    *,
    draft_adj_a: float = 0.0,
    team_a: str = "Team A",
    team_b: str = "Team B",
    max_prob: float = 0.95,
) -> LiveAnalysis:
    side = snap.team_a_side.strip().lower()
    if side not in ("radiant", "dire"):
        raise ValueError("team_a_side must be 'radiant' or 'dire'")
    side_sign = 1.0 if side == "radiant" else -1.0

    warnings: list[str] = []
    t = max(0, snap.game_time_sec)
    minutes = t / 60.0
    if snap.game_time_sec < 0:
        warnings.append("Negative game time clamped to 0.")

    w = 1.0 - math.exp(-t / TAU)
    draft_decay = math.exp(-t / DRAFT_TAU)

    pre = _clamp(pre_match_prob_a, 0.02, 0.98)
    prior_prob = _clamp(pre + draft_adj_a * draft_decay, 0.02, 0.98)
    prior_scale = 1.0 - PRIOR_FADE * w

    elo_logit = logit(pre) * prior_scale
    draft_logit = (logit(prior_prob) - logit(pre)) * prior_scale
    side_logit = side_sign * SIDE_BIAS * (1.0 - w)

    ratio = _clamp(snap.team_a_nw_lead / team_networth_estimate(minutes), -0.5, 0.5)
    nw_logit = NW_GAIN * ratio * w

    kill_diff = snap.team_a_kills - snap.team_b_kills
    kill_logit = KILL_GAIN * math.tanh(kill_diff / (8.0 + 0.6 * minutes)) * w

    parts = {
        "Pre-match Elo": elo_logit,
        "Draft": draft_logit,
        "Side": side_logit,
        "Net worth": nw_logit,
        "Kills": kill_logit,
    }
    total = sum(parts.values())
    final = sigmoid(_squash(total, max_prob))

    details = {
        "Pre-match Elo": f"prior {pre * 100:.0f}%, weight {prior_scale * 100:.0f}%",
        "Draft": f"decayed edge {draft_adj_a * draft_decay * 100:+.1f}%",
        "Side": f"Team A on {side}",
        "Net worth": f"Team A lead {snap.team_a_nw_lead:+,} (~{ratio * 100:+.1f}% of team economy)",
        "Kills": f"{snap.team_a_kills}-{snap.team_b_kills} at {minutes:.0f} min",
    }
    drivers: list[Driver] = []
    for key, val in parts.items():
        effect = (final - sigmoid(_squash(total - val, max_prob))) * 100.0
        if abs(effect) >= 0.1:
            drivers.append(Driver(key if key != "Net worth" else "Net worth advantage", effect, details[key]))
    drivers.sort(key=lambda d: abs(d.effect_pp), reverse=True)

    if minutes < 15:
        timing = "early game - draft and laning still matter a lot"
    elif minutes < 30:
        timing = "mid game - draft influence fading, objectives/net worth dominate"
    else:
        timing = "late game - draft mostly priced into game state; one fight can flip it"

    # Volatility: never reports 'Low' - Dota can swing in a single teamfight.
    if minutes < 12 or (abs(ratio) < 0.06 and minutes < 30):
        vol = "High"
    elif minutes < 30 or abs(ratio) < 0.12:
        vol = "Medium"
    else:
        vol = "Medium-Low"
    if minutes < 10:
        warnings.append("Very early: leads of this size often do not decide games.")
    if abs(ratio) < 0.05:
        warnings.append("Net worth is near even - the estimate leans on pre-match priors.")
    if minutes >= 35:
        warnings.append("Late game: buybacks, Aegis and mega creeps can reverse a lead.")
    if abs(snap.team_a_nw_lead) > 0.5 * team_networth_estimate(minutes):
        warnings.append("Net worth lead capped for the model - check the input.")

    band = (0.04 + 0.14 * math.exp(-t / 1200.0))
    low, high = max(0.0, final - band), min(1.0, final + band)

    return LiveAnalysis(team_a, team_b, pre, final, drivers, vol, low, high, timing, warnings)


# --------------------------------------------------------------------------- #
# Sample cases / self-tests:  python live.py
# --------------------------------------------------------------------------- #
def run_self_tests() -> None:
    S = LiveSnapshot
    cases = {
        "5 min, +1.2k lead": (0.50, S(300, 4, 2, 1200, "radiant")),
        "20 min, +8k lead (3rd map style)": (0.45, S(1200, 18, 12, 8000, "dire")),
        "32 min, +25k lead": (0.50, S(1920, 30, 12, 25000, "radiant")),
        "40 min, -15k, big Elo favourite": (0.70, S(2400, 20, 31, -15000, "radiant")),
        "Absurd +100k at 10 min": (0.50, S(600, 25, 2, 100000, "radiant")),
    }
    for name, (pre, snap) in cases.items():
        res = analyze_live(pre, snap, team_a="Team A", team_b="Team B")
        print(f"\n=== {name} ===\n{res.to_text()}")
        assert 0.04 < res.live_prob_a < 0.96, "probability must stay bounded"

    # Small early lead must not swing wildly.
    early = analyze_live(0.5, S(300, 3, 2, 800, "radiant")).live_prob_a
    assert 0.50 < early < 0.58, early
    # Monotonic in net worth lead.
    probs = [analyze_live(0.5, S(1500, 10, 10, nw, "radiant")).live_prob_a
             for nw in (-10000, -3000, 0, 3000, 10000)]
    assert probs == sorted(probs)
    # Symmetry: swapping teams gives the complement.
    p1 = analyze_live(0.6, S(1500, 14, 9, 6000, "radiant"), draft_adj_a=0.03).live_prob_a
    p2 = analyze_live(0.4, S(1500, 9, 14, -6000, "dire"), draft_adj_a=-0.03).live_prob_a
    assert abs(p1 + p2 - 1.0) < 1e-9
    print("\nAll live.py self-tests passed.")


if __name__ == "__main__":
    run_self_tests()
