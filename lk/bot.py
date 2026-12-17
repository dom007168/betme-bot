"""bot.py - Dota 2 Telegram bot (python-telegram-bot v21+).

Run:
    pip install -r requirements.txt
    export TELEGRAM_BOT_TOKEN="123456:ABC..."
    python bot.py

Optional env: DOTA_DB_PATH, OPENDOTA_API_KEY, ADMIN_IDS="111,222", SYNC_PAGES=3
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import time
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes

from draft import compute_draft, parse_hero_pair
from elo_engine import (Prediction, TeamNotFound, connect, init_db, predict_match,
                        sync_pro_matches)
from live import LiveSnapshot, analyze_live
from mlbb import (
    DEFAULT_TZ,
    get_daily_report,
    get_head_to_head,
    get_prediction_accuracy,
    get_prediction_history,
    get_setting,
    get_team_recent_form,
    get_team_stats,
    init_mlbb_db,
    list_completed_matches,
    list_mlbb_teams,
    list_upcoming_matches,
    predict_mlbb,
    record_mlbb_match,
    schedule_mlbb_match,
    select_daily_best_picks,
    set_setting,
    sync_pandascore_mlbb,
)

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("dota_bot")

SYNC_INTERVAL = 3 * 60
SYNC_PAGES = int(os.getenv("SYNC_PAGES", "5"))
MANUAL_SYNC_COOLDOWN = 60
ADMIN_IDS = {int(x) for x in os.getenv("ADMIN_IDS", "").split(",") if x.strip().isdigit()}
SYNC_LOCK = asyncio.Lock()
VS_RE = re.compile(r"\s+vs\.?\s+", re.I)

HELP = (
    "🎮 Betme_bot — Dota 2 & MLBB Prediction Bot\n\n"
    "📱 MLBB Commands:\n"
    "/mlbb Team A vs Team B — Match prediction\n"
    "/mlbb Team A vs Team B | time=12:00 | gold=3.5k | kills=14-8\n"
    "/mlbb_schedule Team A vs Team B | tourney=MPL | format=BO3\n"
    "/mlbb_add Team A vs Team B | winner=Team A\n"
    "/today — Today's best MLBB picks\n"
    "/upcoming — Upcoming MLBB matches\n"
    "/results — Completed MLBB results\n"
    "/daily_report — Today's prediction performance\n"
    "/performance — Historical accuracy dashboard\n"
    "/compare Team A vs Team B — Compare two teams\n"
    "/stats Team Name — Team statistics\n"
    "/top — Top 10 MLBB Elo rankings\n"
    "/history — Recent prediction history\n"
    "/accuracy — Prediction accuracy\n"
    "/settings — Daily analysis settings\n\n"
    "⚔️ Dota 2 Commands:\n"
    "/predict Team A vs Team B\n"
    "/draft Team A vs Team B | Hero1, ... vs Hero6, ...\n"
    "/live Team A vs Team B | time=22:30 | nw=5400 | kills=18-12 | side=radiant\n"
    "/sync — Synchronize database (auto every 3 min)\n\n"
    "ប្រើ /mlbb ឬ /predict ដើម្បីព្យាករណ៍ការប្រកួត។"
)


# --------------------------------------------------------------------------- #
# Blocking jobs (run via asyncio.to_thread, each with its own SQLite connection)
# --------------------------------------------------------------------------- #
def _sync_job() -> dict[str, int]:
    conn = connect()
    try:
        init_db(conn)
        return sync_pro_matches(conn, pages=SYNC_PAGES)
    finally:
        conn.close()


def _split_matchup(text: str) -> tuple[str, str]:
    parts = VS_RE.split(text.strip(), maxsplit=1)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError("Use: /predict Team A vs Team B")
    return parts[0].strip(), parts[1].strip()


def format_prediction(p: Prediction, draft_text: str | None) -> str:
    predicted_winner = p.team_a if p.prob_a >= p.prob_b else p.team_b
    elo_diff = abs(p.elo_a - p.elo_b)
    lines = [
        "🏆 DOTA 2 MATCH PREDICTION\n",
        f"Team A: {p.team_a}",
        f"Elo Rating: {p.elo_a:.0f}",
        f"Win Probability: {p.prob_a * 100:.1f}%\n",
        f"Team B: {p.team_b}",
        f"Elo Rating: {p.elo_b:.0f}",
        f"Win Probability: {p.prob_b * 100:.1f}%\n",
        "📊 MATCH ANALYSIS",
        f"- Elo Difference: {elo_diff:.0f} points",
        f"- Predicted Winner: {predicted_winner}",
        f"- Historical Matches: {p.games_a + p.games_b} recorded ({p.games_a} | {p.games_b})",
        f"- Confidence: {p.confidence_text}",
        "- Model: Elo Rating" + (" + Draft" if draft_text else ""),
    ]
    if draft_text:
        lines += ["", draft_text]
    if p.alternatives_a or p.alternatives_b:
        alts = ", ".join(p.alternatives_a + p.alternatives_b)
        lines.append(f"\nOther name matches: {alts}")
    lines.append("\n⚠️ Predictions are statistical estimates, not guaranteed results.")
    return "\n".join(lines)


def _predict_job(raw: str, chat_id: int | None, require_heroes: bool) -> str:
    matchup, _, hero_part = raw.partition("|")
    if require_heroes and not hero_part.strip():
        raise ValueError("Use: /draft Team A vs Team B | heroesA vs heroesB")
    qa, qb = _split_matchup(matchup)
    conn = connect()
    try:
        init_db(conn)
        draft = None
        draft_text = None
        if hero_part.strip():
            names_a, names_b = parse_hero_pair(hero_part)
            draft = compute_draft(conn, names_a, names_b)
        pred = predict_match(conn, qa, qb, draft_adj=draft.adj if draft else 0.0,
                             note="draft" if draft else "", chat_id=chat_id)
        if draft:
            draft_text = "🧙 Draft / ដ្រាហ្វ\n" + draft.describe(pred.team_a, pred.team_b)
        return format_prediction(pred, draft_text)
    finally:
        conn.close()


def _parse_nw(s: str) -> int:
    s = s.lower().replace(",", "").replace("_", "").strip()
    mult = 1000 if s.endswith("k") else 1
    return int(float(s.rstrip("k")) * mult)


def _parse_time(s: str) -> int:
    s = s.strip()
    if ":" in s:
        m, sec = s.split(":", 1)
        return int(m) * 60 + int(sec)
    return int(float(s) * 60)


def _live_job(raw: str) -> str:
    parts = [p.strip() for p in raw.split("|")]
    qa, qb = _split_matchup(parts[0])
    kv: dict[str, str] = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            kv[k.strip().lower()] = v.strip()
    if "time" not in kv or "nw" not in kv:
        raise ValueError("Need time=... and nw=... / ត្រូវការ time និង nw")
    ka, kb = 0, 0
    if "kills" in kv:
        ka_s, kb_s = re.split(r"[-:]", kv["kills"], maxsplit=1)
        ka, kb = int(ka_s), int(kb_s)
    snap = LiveSnapshot(_parse_time(kv["time"]), ka, kb, _parse_nw(kv["nw"]),
                        kv.get("side", "radiant"))
    conn = connect()
    try:
        init_db(conn)
        pred = predict_match(conn, qa, qb, log_it=False)
    finally:
        conn.close()
    res = analyze_live(pred.elo_prob_a, snap, team_a=pred.team_a, team_b=pred.team_b)
    return res.to_text()


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #
def _main_menu_kb() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("📱 MLBB", callback_data="menu:mlbb"),
            InlineKeyboardButton("⚔️ DOTA 2", callback_data="menu:dota2"),
        ],
        [InlineKeyboardButton("🏆 Daily Best Picks", callback_data="menu:picks")],
        [InlineKeyboardButton("📅 Upcoming Matches", callback_data="menu:upcoming")],
        [InlineKeyboardButton("📊 Statistics", callback_data="menu:stats")],
        [InlineKeyboardButton("📈 Performance", callback_data="menu:performance")],
        [InlineKeyboardButton("⚙️ Settings", callback_data="menu:settings")],
        [InlineKeyboardButton("❓ Help", callback_data="menu:help")],
    ])


def _back_menu_kb(back_to: str = "menu:main") -> InlineKeyboardMarkup:
    buttons = [[InlineKeyboardButton("🏠 Main Menu", callback_data="menu:main")]]
    if back_to != "menu:main":
        buttons[0].insert(0, InlineKeyboardButton("⬅️ Back", callback_data=back_to))
    return InlineKeyboardMarkup(buttons)


async def start_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message and update.message.text and update.message.text.startswith("/help"):
        await update.message.reply_text(HELP)
        return
    await update.message.reply_html(
        "<b>BETME_BOT</b>\nEsports Prediction &amp; Analytics",
        reply_markup=_main_menu_kb(),
    )


async def _reply_job(update: Update, fn, *args) -> None:
    try:
        text = await asyncio.to_thread(fn, *args)
    except (TeamNotFound, ValueError) as exc:
        text = f"⚠️ {exc}"
    except Exception:
        log.exception("handler failed")
        text = "❌ Internal error / មានបញ្ហា។ សូមព្យាយាមម្តងទៀត។"
    await update.message.reply_text(text)


async def predict_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    raw = " ".join(context.args or [])
    await _reply_job(update, _predict_job, raw, update.effective_chat.id, False)


async def draft_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    raw = " ".join(context.args or [])
    await _reply_job(update, _predict_job, raw, update.effective_chat.id, True)


async def live_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await _reply_job(update, _live_job, " ".join(context.args or []))


async def sync_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    uid = update.effective_user.id if update.effective_user else 0
    if ADMIN_IDS and uid not in ADMIN_IDS:
        await update.message.reply_text("⛔ Admin only / សម្រាប់អ្នកគ្រប់គ្រងប៉ុណ្ណោះ។")
        return
    last = context.bot_data.get("last_manual_sync", 0.0)
    if uid not in ADMIN_IDS and time.time() - last < MANUAL_SYNC_COOLDOWN:
        await update.message.reply_text("⏳ Please wait a minute / សូមរង់ចាំមួយនាទី។")
        return
    if SYNC_LOCK.locked():
        await update.message.reply_text("⏳ A sync is already running / កំពុង Sync រួចហើយ។")
        return
    context.bot_data["last_manual_sync"] = time.time()
    await update.message.reply_text("🔄 Syncing... / កំពុងធ្វើបច្ចុប្បន្នភាព...")
    try:
        async with SYNC_LOCK:
            r = await asyncio.to_thread(_sync_job)
    except Exception as exc:
        log.exception("manual sync failed")
        await update.message.reply_text(f"❌ Sync failed / បរាជ័យ: {exc}")
        return
    fetched = r.get("fetched", 0)
    valid = r.get("valid", 0)
    applied = r.get("applied", 0)
    skipped = r.get("skipped", 0)
    invalid = max(0, fetched - valid)
    status_note = "Database is up to date. No new matches found." if applied == 0 else f"Added {applied} new match record(s)."
    await update.message.reply_text(
        "🔄 DATABASE SYNC REPORT\n\n"
        "Status: Completed\n\n"
        f"📥 Fetched: {fetched}\n"
        f"✅ Valid: {valid}\n"
        f"🆕 New records: {applied}\n"
        f"♻️ Already stored: {skipped}\n"
        f"❌ Invalid: {invalid}\n"
        "⚠️ Errors: 0\n\n"
        f"Result: {status_note}"
    )


async def auto_sync_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    if SYNC_LOCK.locked():
        return
    try:
        async with SYNC_LOCK:
            r = await asyncio.to_thread(_sync_job)
        log.info("auto-sync ok: %s", r)
    except Exception:
        log.exception("auto-sync failed (will retry next cycle)")


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.error("Unhandled error", exc_info=context.error)


async def mlbb_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = " ".join(context.args).strip()
    if not text:
        await update.message.reply_text("Usage: /mlbb Team A vs Team B [| time=12:00 | gold=3.5k | kills=14-8]")
        return

    parts = [p.strip() for p in text.split("|")]
    teams_part = parts[0]
    m = VS_RE.split(teams_part, maxsplit=1)
    if len(m) != 2:
        await update.message.reply_text("Use 'vs' between team names, e.g. /mlbb ONIC vs RRQ")
        return

    live_params: dict[str, str] = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            live_params[k.strip().lower()] = v.strip()

    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return predict_mlbb(conn, m[0], m[1], live_params or None)
        finally:
            conn.close()

    try:
        res = await asyncio.to_thread(_run)
    except ValueError as e:
        await update.message.reply_text(f"Invalid input: {e}")
        return

    lines = [
        "🏆 MLBB MATCH PREDICTION\n",
        f"Team A: {res.team_a}",
        f"Elo Rating: {res.elo_a:.0f}",
        f"Win Probability: {res.prob_a * 100:.1f}%\n",
        f"Team B: {res.team_b}",
        f"Elo Rating: {res.elo_b:.0f}",
        f"Win Probability: {res.prob_b * 100:.1f}%\n",
        "📊 MATCH ANALYSIS",
        f"- Elo Difference: {res.elo_diff:.0f} points",
        f"- Predicted Winner: {res.predicted_winner}",
        f"- Historical Matches: {res.historical_matches} recorded",
        f"- Confidence: {res.confidence}",
        f"- Model: {res.model_version}",
    ]
    if res.live_note:
        lines.append(f"- Live: {res.live_note}")
    lines.append("\n⚠️ Predictions are statistical estimates, not guaranteed results.")
    kb = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🏆 Top 10", callback_data="nav:top"),
            InlineKeyboardButton("🎯 Accuracy", callback_data="nav:accuracy"),
        ]
    ])
    await update.message.reply_text("\n".join(lines), reply_markup=kb)


async def mlbb_add_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = " ".join(context.args).strip()
    parts = [p.strip() for p in text.split("|")]
    if len(parts) < 2 or "=" not in parts[1]:
        await update.message.reply_text("Usage: /mlbb_add Team A vs Team B | winner=Team A")
        return

    m = VS_RE.split(parts[0], maxsplit=1)
    if len(m) != 2:
        await update.message.reply_text("Use 'vs' between team names, e.g. /mlbb_add ONIC vs RRQ | winner=ONIC")
        return

    _, winner = parts[1].split("=", 1)

    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return record_mlbb_match(conn, m[0], m[1], winner)
        finally:
            conn.close()

    try:
        elo_a, elo_b, resolved = await asyncio.to_thread(_run)
    except ValueError as e:
        await update.message.reply_text(f"Error: {e}")
        return

    msg = f"✅ Recorded MLBB match: {m[0].strip()} ({elo_a:.0f}) vs {m[1].strip()} ({elo_b:.0f})"
    for r in resolved:
        icon = "✅ CORRECT" if r["status"] == "Correct" else "❌ INCORRECT"
        msg += (
            f"\n\n🏁 MATCH COMPLETED\n"
            f"Match: {r['team_a']} vs {r['team_b']}\n"
            f"Predicted Winner: {r['predicted_winner']}\n"
            f"Actual Winner: {r['actual_winner']}\n"
            f"Prediction Status: {icon}\n"
            f"Predicted Probability: {r['win_prob'] * 100:.1f}%"
        )
    await update.message.reply_text(msg)


async def mlbb_teams_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await top_cmd(update, context)


def _format_top_text() -> str:
    conn = connect()
    try:
        init_mlbb_db(conn)
        rows = list_mlbb_teams(conn, limit=10)
    finally:
        conn.close()
    if not rows:
        return "🏆 MLBB TEAM RANKINGS\n\nNo MLBB teams recorded yet. Use /mlbb_add or /mlbb first."
    lines = ["🏆 MLBB TEAM RANKINGS\n"]
    for i, r in enumerate(rows, 1):
        lines.append(f"{i}. {r['name']} – {r['elo']:.0f} Elo ({r['wins']}W-{r['losses']}L)")
    return "\n".join(lines)


def _format_accuracy_text() -> str:
    conn = connect()
    try:
        init_mlbb_db(conn)
        s = get_prediction_accuracy(conn)
    finally:
        conn.close()
    return (
        "🎯 PREDICTION ACCURACY\n\n"
        f"• Total predictions: {s['total']}\n"
        f"✅ Correct: {s['correct']}\n"
        f"❌ Incorrect: {s['incorrect']}\n"
        f"⏳ Pending: {s['pending']}\n\n"
        f"📊 Overall Accuracy: {s['overall']:.1f}%\n"
        f"📅 Last 7 days: {s['acc_7d']:.1f}%\n"
        f"📅 Last 30 days: {s['acc_30d']:.1f}%"
    )


async def top_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = await asyncio.to_thread(_format_top_text)
    await update.message.reply_text(text)


async def stats_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    team = " ".join(context.args).strip()
    if not team:
        await update.message.reply_text("Usage: /stats Team Name")
        return

    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return get_team_stats(conn, team)
        finally:
            conn.close()

    s = await asyncio.to_thread(_run)
    if s is None:
        await update.message.reply_text(f"Team '{team}' not found. Record a match with /mlbb_add first.")
        return

    r5 = " ".join(s["recent_5"]) if s["recent_5"] else "No matches"
    r10 = " ".join(s["recent_10"]) if s["recent_10"] else "No matches"
    await update.message.reply_text(
        f"📊 TEAM PERFORMANCE\n{s['name']}\n\n"
        f"• Elo Rating: {s['elo']:.0f}\n"
        f"• Matches: {s['matches']} ({s['wins']}W - {s['losses']}L)\n"
        f"• Win Rate: {s['win_rate']:.1f}%\n"
        f"• Highest Elo: {s['highest_elo']:.0f}\n"
        f"• Lowest Elo: {s['lowest_elo']:.0f}\n"
        f"• Recent 5: {r5}\n"
        f"• Recent 10: {r10}"
    )


async def compare_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = " ".join(context.args).strip()
    m = VS_RE.split(text, maxsplit=1)
    if len(m) != 2:
        await update.message.reply_text("Usage: /compare Team A vs Team B")
        return

    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            sa = get_team_stats(conn, m[0])
            sb = get_team_stats(conn, m[1])
            h2h = get_head_to_head(conn, m[0], m[1])
            return sa, sb, h2h
        finally:
            conn.close()

    sa, sb, (total_h2h, wins_a, wins_b) = await asyncio.to_thread(_run)
    if sa is None or sb is None:
        missing = m[0] if sa is None else m[1]
        await update.message.reply_text(f"Team '{missing}' not found. Record a match with /mlbb_add first.")
        return

    r5_a = " ".join(sa["recent_5"]) if sa["recent_5"] else "-"
    r5_b = " ".join(sb["recent_5"]) if sb["recent_5"] else "-"
    await update.message.reply_text(
        f"⚔️ TEAM COMPARISON\n\n"
        f"1️⃣ {sa['name']}\n"
        f"• Elo: {sa['elo']:.0f} | WR: {sa['win_rate']:.1f}% ({sa['wins']}W-{sa['losses']}L)\n"
        f"• Recent 5: {r5_a}\n\n"
        f"2️⃣ {sb['name']}\n"
        f"• Elo: {sb['elo']:.0f} | WR: {sb['win_rate']:.1f}% ({sb['wins']}W-{sb['losses']}L)\n"
        f"• Recent 5: {r5_b}\n\n"
        f"🤝 Head-to-Head ({total_h2h} matches): {sa['name']} {wins_a} - {wins_b} {sb['name']}"
    )


async def history_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return get_prediction_history(conn, limit=10)
        finally:
            conn.close()

    rows = await asyncio.to_thread(_run)
    if not rows:
        await update.message.reply_text("📜 No predictions recorded yet. Use /mlbb Team A vs Team B first.")
        return

    lines = ["📜 RECENT PREDICTIONS\n"]
    for r in rows:
        icon = {"Correct": "✅", "Incorrect": "❌"}.get(r["status"], "⏳")
        lines.append(
            f"{icon} {r['team_a']} vs {r['team_b']}\n"
            f"   Pick: {r['predicted_winner']} ({r['win_prob'] * 100:.1f}%) | {r['status']}"
        )
    await update.message.reply_text("\n".join(lines))


async def accuracy_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = await asyncio.to_thread(_format_accuracy_text)
    await update.message.reply_text(text)


async def menu_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    await q.answer()
    data = q.data or "menu:main"

    if data == "menu:main":
        await q.edit_message_text(
            "<b>BETME_BOT</b>\nEsports Prediction &amp; Analytics",
            parse_mode="HTML",
            reply_markup=_main_menu_kb(),
        )
    elif data == "menu:mlbb":
        await q.edit_message_text(
            "<b>📱 MLBB Analytics</b>\n\n"
            "• <code>/mlbb Team A vs Team B</code>\n"
            "• <code>/compare Team A vs Team B</code>\n"
            "• <code>/stats Team Name</code>\n"
            "• <code>/top</code> — Top 10 Elo",
            parse_mode="HTML",
            reply_markup=_back_menu_kb(),
        )
    elif data == "menu:dota2":
        await q.edit_message_text(
            "<b>⚔️ DOTA 2 Analytics</b>\n\n"
            "• <code>/predict Team A vs Team B</code>\n"
            "• <code>/draft Team A vs Team B | Heroes</code>\n"
            "• <code>/live Team A vs Team B | time=22:30 | nw=5.4k</code>",
            parse_mode="HTML",
            reply_markup=_back_menu_kb(),
        )
    elif data == "menu:picks":
        text = await asyncio.to_thread(_format_today_text)
        await q.edit_message_text(text, reply_markup=_back_menu_kb())
    elif data == "menu:upcoming":
        rows = await asyncio.to_thread(lambda: (lambda c: (init_mlbb_db(c), list_upcoming_matches(c, 15), c.close()))(connect())[1])
        if not rows:
            txt = "📅 <b>UPCOMING MATCHES</b>\n\nNo upcoming matches scheduled."
        else:
            txt = "📅 <b>UPCOMING MATCHES</b>\n\n" + "\n".join(
                f"• {r['team_a']} vs {r['team_b']} ({r['format']})" for r in rows
            )
        await q.edit_message_text(txt, parse_mode="HTML", reply_markup=_back_menu_kb())
    elif data == "menu:stats":
        text = await asyncio.to_thread(_format_top_text)
        await q.edit_message_text(text, reply_markup=_back_menu_kb())
    elif data == "menu:performance":
        text = await asyncio.to_thread(_format_accuracy_text)
        await q.edit_message_text(text, reply_markup=_back_menu_kb())
    elif data == "menu:settings":
        await q.edit_message_text(
            "⚙️ <b>SETTINGS</b>\n\nUse <code>/settings</code> to view or update thresholds.",
            parse_mode="HTML",
            reply_markup=_back_menu_kb(),
        )
    elif data == "menu:help":
        await q.edit_message_text(HELP, reply_markup=_back_menu_kb())


async def nav_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    q = update.callback_query
    await q.answer()
    if q.data == "nav:top":
        text = await asyncio.to_thread(_format_top_text)
        await q.message.reply_text(text)
    elif q.data == "nav:accuracy":
        text = await asyncio.to_thread(_format_accuracy_text)
        await q.message.reply_text(text)


def _format_today_text() -> str:
    date_str = datetime.now(ZoneInfo(DEFAULT_TZ)).strftime("%Y-%m-%d")
    conn = connect()
    try:
        init_mlbb_db(conn)
        avail, picks = select_daily_best_picks(conn, date_str)
    finally:
        conn.close()

    if not picks:
        return (
            "📭 DAILY MLBB BEST PICKS\n\n"
            f"Date: {date_str}\n\n"
            "No suitable matches found today.\n"
            "There are currently no matches that meet the prediction quality requirements."
        )

    medals = ["🥇", "🥈", "🥉"]
    lines = [
        "🏆 BETME_BOT DAILY BEST PICKS\n",
        f"📅 Date: {date_str}",
        f"📊 Available Matches: {avail}",
        f"🎯 Selected Matches: {len(picks)}\n",
        "━━━━━━━━━━━━━━━━",
    ]
    for i, p in enumerate(picks, 1):
        medal = medals[i - 1] if i <= 3 else f"#{i}"
        lines += [
            f"\n{medal} PICK #{i}\n",
            f"{p.team_a} vs {p.team_b}",
            f"{p.team_a} Win: {p.prob_a * 100:.1f}%",
            f"{p.team_b} Win: {p.prob_b * 100:.1f}%\n",
            f"⭐ Predicted Winner: {p.predicted_winner}\n",
            "Elo:",
            f"{p.team_a}: {p.elo_a:.0f}",
            f"{p.team_b}: {p.elo_b:.0f}\n",
            f"Confidence: {p.confidence}\n",
            "━━━━━━━━━━━━━━━━",
        ]
    lines.append("\n⚠️ Important: These are statistical estimates, not guaranteed outcomes.")
    return "\n".join(lines)


async def today_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = await asyncio.to_thread(_format_today_text)
    await update.message.reply_text(text)


async def mlbb_schedule_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = " ".join(context.args).strip()
    parts = [p.strip() for p in text.split("|")]
    m = VS_RE.split(parts[0], maxsplit=1) if parts else []
    if len(m) != 2:
        await update.message.reply_text("Usage: /mlbb_schedule Team A vs Team B [| tourney=MPL | format=BO3]")
        return
    kv = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            kv[k.strip().lower()] = v.strip()

    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return schedule_mlbb_match(
                conn, m[0], m[1],
                tournament=kv.get("tourney", ""),
                match_format=kv.get("format", "BO3"),
            )
        finally:
            conn.close()

    uid = await asyncio.to_thread(_run)
    await update.message.reply_text(f"📅 Scheduled MLBB match: {m[0].strip()} vs {m[1].strip()} (ID: {uid})")


async def upcoming_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return list_upcoming_matches(conn, limit=15)
        finally:
            conn.close()

    rows = await asyncio.to_thread(_run)
    if not rows:
        await update.message.reply_text("📅 No upcoming MLBB matches scheduled. Use /mlbb_schedule to add one.")
        return
    lines = ["📅 UPCOMING MLBB MATCHES\n"]
    for r in rows:
        t = f" [{r['tournament']}]" if r["tournament"] else ""
        lines.append(f"• {r['team_a']} vs {r['team_b']} ({r['format']}){t}")
    await update.message.reply_text("\n".join(lines))


async def results_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return list_completed_matches(conn, limit=10)
        finally:
            conn.close()

    rows = await asyncio.to_thread(_run)
    if not rows:
        await update.message.reply_text("🏁 No completed MLBB matches recorded yet.")
        return
    lines = ["🏁 COMPLETED MLBB RESULTS\n"]
    for r in rows:
        score = f" ({r['final_score']})" if r["final_score"] else ""
        lines.append(f"• {r['team_a']} vs {r['team_b']} → Winner: {r['winner']}{score}")
    await update.message.reply_text("\n".join(lines))


async def daily_report_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    date_str = datetime.now(ZoneInfo(DEFAULT_TZ)).strftime("%Y-%m-%d")

    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return get_daily_report(conn, date_str)
        finally:
            conn.close()

    r = await asyncio.to_thread(_run)
    await update.message.reply_text(
        f"📊 DAILY PERFORMANCE REPORT ({date_str})\n\n"
        f"Total Selected: {r['total']}\n"
        f"Completed: {r['completed']}\n"
        f"Pending: {r['pending']}\n"
        f"Correct: {r['correct']}\n"
        f"Incorrect: {r['incorrect']}\n\n"
        f"Accuracy: {r['accuracy']:.2f}%"
    )


async def performance_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return get_prediction_accuracy(conn)
        finally:
            conn.close()

    s = await asyncio.to_thread(_run)
    await update.message.reply_text(
        "📈 HISTORICAL PERFORMANCE DASHBOARD\n\n"
        f"• Today's Accuracy: {s['acc_1d']:.1f}%\n"
        f"• Last 7 Days: {s['acc_7d']:.1f}%\n"
        f"• Last 30 Days: {s['acc_30d']:.1f}%\n"
        f"• All-Time Accuracy: {s['overall']:.1f}%\n\n"
        f"Total Predictions: {s['total']}\n"
        f"✅ Correct: {s['correct']} | ❌ Incorrect: {s['incorrect']} | ⏳ Pending: {s['pending']}"
    )


async def settings_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    args = context.args
    if len(args) == 2:
        k, v = args[0].strip(), args[1].strip()
        if k not in {"min_prob", "pref_prob", "min_games", "max_picks", "min_picks", "notify_chat_id"}:
            await update.message.reply_text("Allowed keys: min_prob, pref_prob, min_games, max_picks, min_picks, notify_chat_id")
            return
        await asyncio.to_thread(lambda: (lambda c: (init_mlbb_db(c), set_setting(c, k, v), c.close()))(connect()))
        await update.message.reply_text(f"⚙️ Updated {k} = {v}")
        return

    def _run():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return {k: get_setting(conn, k) for k in ("min_prob", "pref_prob", "min_games", "max_picks", "min_picks", "notify_chat_id", "tz")}
        finally:
            conn.close()

    cfg = await asyncio.to_thread(_run)
    await update.message.reply_text(
        "⚙️ DAILY ANALYSIS SETTINGS\n\n"
        + "\n".join(f"• {k}: {v or '(not set)'}" for k, v in cfg.items())
        + "\n\nUpdate with: /settings <key> <value>"
    )


async def daily_picks_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    def _get_chat():
        conn = connect()
        try:
            init_mlbb_db(conn)
            return get_setting(conn, "notify_chat_id")
        finally:
            conn.close()

    chat_id = await asyncio.to_thread(_get_chat)
    if not chat_id:
        return
    text = await asyncio.to_thread(_format_today_text)
    await context.bot.send_message(chat_id=int(chat_id), text=text)


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("BOT_TOKEN")
    if not token:
        sys.exit("Set TELEGRAM_BOT_TOKEN (or BOT_TOKEN) first.")

    conn = connect()
    init_db(conn)
    init_mlbb_db(conn)
    conn.close()

    app = (
        Application.builder()
        .token(token)
        .connect_timeout(30)
        .read_timeout(30)
        .write_timeout(30)
        .build()
    )
    if app.job_queue is None:
        sys.exit('JobQueue missing. Install: pip install "python-telegram-bot[job-queue]>=21"')

    app.add_handler(CommandHandler(["start", "help"], start_cmd))
    app.add_handler(CommandHandler("predict", predict_cmd))
    app.add_handler(CommandHandler("draft", draft_cmd))
    app.add_handler(CommandHandler("live", live_cmd))
    app.add_handler(CommandHandler("sync", sync_cmd))
    app.add_handler(CommandHandler("mlbb", mlbb_cmd))
    app.add_handler(CommandHandler("mlbb_add", mlbb_add_cmd))
    app.add_handler(CommandHandler("mlbb_teams", mlbb_teams_cmd))
    app.add_handler(CommandHandler("top", top_cmd))
    app.add_handler(CommandHandler("stats", stats_cmd))
    app.add_handler(CommandHandler("compare", compare_cmd))
    app.add_handler(CommandHandler("history", history_cmd))
    app.add_handler(CommandHandler("accuracy", accuracy_cmd))
    app.add_handler(CommandHandler("today", today_cmd))
    app.add_handler(CommandHandler("upcoming", upcoming_cmd))
    app.add_handler(CommandHandler("results", results_cmd))
    app.add_handler(CommandHandler("daily_report", daily_report_cmd))
    app.add_handler(CommandHandler("performance", performance_cmd))
    app.add_handler(CommandHandler("settings", settings_cmd))
    app.add_handler(CommandHandler("mlbb_schedule", mlbb_schedule_cmd))
    app.add_handler(CallbackQueryHandler(menu_callback, pattern=r"^menu:"))
    app.add_handler(CallbackQueryHandler(nav_callback, pattern=r"^nav:"))
    app.add_error_handler(on_error)

    app.job_queue.run_repeating(auto_sync_job, interval=SYNC_INTERVAL, first=5, name="auto_sync")
    app.job_queue.run_daily(
        daily_picks_job,
        time=dtime(hour=8, minute=0, tzinfo=ZoneInfo(DEFAULT_TZ)),
        name="daily_picks_8am",
    )
    log.info("Bot started. Auto-sync every %d min.", SYNC_INTERVAL // 60)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
