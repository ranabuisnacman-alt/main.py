import os
import re
import time
import asyncio
import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
import pandas as pd
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

# Railway Variables:
# OTC_BOT_TOKEN = Telegram bot token
# OTC_API_KEY   = OTCFeed API key
BOT_TOKEN = os.getenv("OTC_BOT_TOKEN")
API_KEY = os.getenv("OTC_API_KEY")
API_BASE = "https://otcfeed.com"
PKT = ZoneInfo("Asia/Karachi")
MAX_PAIRS_PER_SCAN = 15
CANDLE_TIMEFRAME = "2m"
TRADE_DURATION_SECONDS = 120

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO,
)
# httpx logs request URLs, which contain the bot token
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("quotex-otc-live15")

if not BOT_TOKEN:
    raise RuntimeError("Missing Railway variable: OTC_BOT_TOKEN")
if not API_KEY:
    raise RuntimeError("Missing Railway variable: OTC_API_KEY")


class OTCFeedError(Exception):
    pass


def api_get(path: str, params: dict | None = None) -> dict:
    try:
        response = requests.get(
            API_BASE + path,
            params=params or {},
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=20,
        )
    except requests.RequestException as exc:
        raise OTCFeedError(f"OTCFeed connection failed: {exc}") from exc

    try:
        body = response.json()
    except ValueError as exc:
        raise OTCFeedError(
            f"OTCFeed returned non-JSON data (HTTP {response.status_code})."
        ) from exc

    if not response.ok or body.get("ok") is False:
        code = body.get("code", "api_error")
        message = body.get("error", "Unknown API error")
        raise OTCFeedError(f"HTTP {response.status_code} ({code}): {message}")
    return body


def rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    avg_loss = loss.ewm(
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    rs = avg_gain / avg_loss.where(avg_loss != 0)
    value = 100 - (100 / (1 + rs))
    value = value.where(avg_loss != 0, 100)
    value = value.where(avg_gain != 0, 0)
    return value


def get_current_quotex_pairs() -> tuple[list[dict], int, int]:
    """Return up to 15 currently live, unlocked Quotex OTC symbols."""
    data = api_get("/v1/symbols")
    all_quotex_otc = [
        item for item in data.get("symbols", [])
        if str(item.get("broker", "")).lower() == "quotex"
        and str(item.get("symbol", "")).lower().endswith("_otc")
    ]

    unlocked = [x for x in all_quotex_otc if x.get("locked") is not True]

    # Only scan pairs the feed says are currently live, recently updated,
    # and marked active for trading. Do not infer availability from payout alone.
    live_now = []
    for item in unlocked:
        payout = item.get("payout") or {}
        if (
            str(item.get("status", "")).upper() == "LIVE"
            and item.get("live") is True
            and payout.get("active") is True
        ):
            live_now.append(item)

    # Prefer higher currently reported payout as a tie-breaker only;
    # it is not a measure of signal accuracy.
    live_now.sort(
        key=lambda x: float((x.get("payout") or {}).get("value") or 0),
        reverse=True,
    )
    return live_now[:MAX_PAIRS_PER_SCAN], len(all_quotex_otc), len(unlocked)


def analyze_pair(info: dict) -> dict:
    symbol = str(info["symbol"])
    payload = api_get(
        "/v1/candles",
        {
            "symbol": symbol,
            "broker": "quotex",
            "tf": CANDLE_TIMEFRAME,
            "limit": 120,
        },
    )

    candles = [
        c for c in payload.get("candles", [])
        if c.get("complete") is True
    ]
    if len(candles) < 50:
        return {
            "symbol": symbol, "candidate": False,
            "reason": f"Only {len(candles)} complete candles",
        }

    df = pd.DataFrame(candles).sort_values("time").drop_duplicates("time")
    for col in ("time", "open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["time", "open", "high", "low", "close"]).reset_index(drop=True)

    if len(df) < 50:
        return {"symbol": symbol, "candidate": False, "reason": "Invalid candle data"}

    # OTCFeed candle time is the START of its interval.
    now_utc = datetime.now(timezone.utc).timestamp()
    latest = df.iloc[-1]
    latest_close_time = float(latest["time"]) + TRADE_DURATION_SECONDS
    if latest_close_time > now_utc + 5 or now_utc - latest_close_time > 180:
        return {"symbol": symbol, "candidate": False, "reason": "Stale candle data"}

    close = df["close"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    rsi = rsi_series(close, 14)
    rsi_now = float(rsi.iloc[-1])

    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(
        span=26, adjust=False
    ).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    prev = df.iloc[-2]
    last = df.iloc[-1]

    call_checks = {
        "EMA9 above EMA21": float(ema9.iloc[-1]) > float(ema21.iloc[-1]),
        "Price above EMA9": float(last["close"]) > float(ema9.iloc[-1]),
        "RSI bullish zone": 50 <= rsi_now <= 68,
        "MACD bullish": float(macd_hist.iloc[-1]) > 0,
        "Bullish candle": float(last["close"]) > float(last["open"])
                          and float(last["close"]) > float(prev["close"]),
    }
    put_checks = {
        "EMA9 below EMA21": float(ema9.iloc[-1]) < float(ema21.iloc[-1]),
        "Price below EMA9": float(last["close"]) < float(ema9.iloc[-1]),
        "RSI bearish zone": 32 <= rsi_now <= 50,
        "MACD bearish": float(macd_hist.iloc[-1]) < 0,
        "Bearish candle": float(last["close"]) < float(last["open"])
                          and float(last["close"]) < float(prev["close"]),
    }

    call_score = sum(call_checks.values())
    put_score = sum(put_checks.values())
    price = float(last["close"])
    ema50_now = float(ema50.iloc[-1])

    if call_score >= 3 and put_score <= 1 and price > ema50_now:
        direction, score, checks = "CALL", call_score, call_checks
    elif put_score >= 3 and call_score <= 1 and price < ema50_now:
        direction, score, checks = "PUT", put_score, put_checks
    else:
        return {
            "symbol": symbol, "candidate": False,
            "reason": f"Mixed confirmations (CALL {call_score}/5, PUT {put_score}/5)",
            "rsi": rsi_now,
        }

    # Ranking is a relative technical score, NOT a probability of winning.
    rsi_target = 59 if direction == "CALL" else 41
    rank = score * 10 - abs(rsi_now - rsi_target) / 10
    payout = info.get("payout") or {}
    return {
        "symbol": symbol,
        "candidate": True,
        "direction": direction,
        "score": score,
        "rank": rank,
        "rsi": rsi_now,
        "factors": [k for k, v in checks.items() if v],
        "payout": payout.get("value"),
    }


def scan_best_live_pair() -> str:
    selected, total, unlocked = get_current_quotex_pairs()
    if not selected:
        return (
            "QUOTEX OTC SCAN\n\n"
            "Is waqt koi pair feed par LIVE + active + unlocked status mein nahi mila.\n"
            f"Quotex OTC symbols listed: {total}; unlocked on your plan: {unlocked}.\n"
            "Kuch dair baad /scan dobara chalayein."
        )

    results = []
    errors = []
    scanned = 0

    # 15 candle requests plus one symbols request stay below 60/min.
    for index, info in enumerate(selected):
        if index:
            time.sleep(1.05)
        try:
            results.append(analyze_pair(info))
            scanned += 1
        except OTCFeedError as exc:
            errors.append(f"{info.get('symbol')}: {exc}")
            # A plan lock or quota error should stop scanning, not retry in a loop.
            message = str(exc).lower()
            if "403" in message or "plan_required" in message or "daily_quota" in message:
                break
        except Exception:
            log.exception("Pair scan failed: %s", info.get("symbol"))
            errors.append(f"{info.get('symbol')}: unexpected error")

    # If no pair could be read, say the scan failed, not that no setup passed.
    if not scanned and errors:
        raise OTCFeedError(errors[0][:240])

    candidates = [r for r in results if r.get("candidate")]
    header = (
        "🔎 QUOTEX OTC LIVE SCAN\n"
        f"Currently live pairs selected: {len(selected)} (maximum {MAX_PAIRS_PER_SCAN})\n"
        f"Pairs analyzed successfully: {scanned}\n"
        "Chart timeframe: 2m | Trade duration: 2m\n\n"
    )

    if not candidates:
        body = (
            "Kisi pair par Balanced filter pass nahi hua.\n"
            "No signal issued. Ye behtar hai bajaye kamzor setup par trade karne ke."
        )
    else:
        candidates.sort(key=lambda x: x["rank"], reverse=True)
        best = candidates[0]
        now = datetime.now(timezone.utc).timestamp()
        entry_epoch = (int(now) // TRADE_DURATION_SECONDS + 1) * TRADE_DURATION_SECONDS
        if entry_epoch - now < 8:
            entry_epoch += TRADE_DURATION_SECONDS
        entry = datetime.fromtimestamp(entry_epoch, timezone.utc).astimezone(PKT)
        expiry = datetime.fromtimestamp(
            entry_epoch + TRADE_DURATION_SECONDS, timezone.utc
        ).astimezone(PKT)
        payout_text = (
            f"{best['payout']}%" if best.get("payout") is not None else "not supplied"
        )
        body = (
            "🏆 TOP QUALIFYING SETUP\n\n"
            f"Pair: {best['symbol']}\n"
            f"Direction: {best['direction']}\n"
            f"Confirmations: {best['score']}/5\n"
            f"RSI(14): {best['rsi']:.1f}\n"
            f"Confirmed factors: {', '.join(best['factors'])}\n"
            f"Entry time: {entry.strftime('%I:%M:%S %p')} PKT\n"
            f"Expiry time: {expiry.strftime('%I:%M:%S %p')} PKT\n"
            f"Current payout: {payout_text}\n"
            f"Other qualifying pairs: {len(candidates) - 1}\n\n"
            "Ranking score sirf indicators ki strength compare karta hai; "
            "ye win probability ya guaranteed accuracy nahi hai. "
            "Quotex chart par entry verify karein; price badal chuki ho to trade skip karein."
        )

    if errors:
        body += "\n\nAPI/scan note: " + errors[0][:240]

    return header + body


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Assalam-o-Alaikum! Quotex OTC Live-15 Scanner connected.\n\n"
        "/scan - up to 15 currently LIVE Quotex OTC pairs scan kare\n"
        "/pairs - current LIVE and available pairs list kare\n"
        "/signal EURUSD_otc - one pair analyze kare\n"
        "/help - commands\n\n"
        "Balanced filter: 3/5 confirmations plus EMA50 trend check."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "/scan — up to 15 currently live, active and plan-unlocked Quotex OTC pairs.\n"
        "/pairs — current available pairs.\n"
        "/signal EURUSD_otc — one pair.\n\n"
        "Free API keys open only 5 different pairs per day. To scan around 15 pairs, "
        "the OTCFeed account must have a plan that unlocks those pairs. "
        "No strategy guarantees winning trades."
    )


async def pairs_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    try:
        selected, total, unlocked = await asyncio.to_thread(get_current_quotex_pairs)
        if not selected:
            text = "No currently LIVE + active + unlocked Quotex OTC pairs."
        else:
            text = (
                "Currently LIVE Quotex OTC pairs:\n\n"
                + "\n".join(
                    f"• {x['symbol']} | payout: "
                    f"{(x.get('payout') or {}).get('value', 'n/a')}%"
                    for x in selected
                )
            )
        text += (
            f"\n\nListed OTC symbols: {total}"
            f"\nUnlocked on your plan: {unlocked}"
            f"\nShown (max {MAX_PAIRS_PER_SCAN}): {len(selected)}"
        )
        await update.message.reply_text(text)
    except OTCFeedError as exc:
        await update.message.reply_text(f"API error: {exc}")


async def scan_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Abhi LIVE, active aur plan-unlocked Quotex OTC pairs ka scan shuru hai. "
        "Maximum 15 pairs check honge; thora waqt lag sakta hai..."
    )
    try:
        result = await asyncio.to_thread(scan_best_live_pair)
        await update.message.reply_text(result)
    except OTCFeedError as exc:
        await update.message.reply_text(f"Scan nahi ho saka: {exc}")
    except Exception:
        log.exception("Live-15 scan failed")
        await update.message.reply_text(
            "Unexpected scan error. Railway Logs check karein; koi signal issue nahi kiya gaya."
        )


async def signal_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Example: /signal EURUSD_otc")
        return
    symbol = context.args[0].strip()
    if not re.fullmatch(r"[A-Za-z0-9]+_otc", symbol, flags=re.IGNORECASE):
        await update.message.reply_text("Example: /signal EURUSD_otc")
        return
    try:
        # Reuse the same live-pair selector and analysis path.
        all_live, _, _ = await asyncio.to_thread(get_current_quotex_pairs)
        info = next((x for x in all_live if x["symbol"].lower() == symbol.lower()), None)
        if not info:
            await update.message.reply_text(
                f"{symbol} is not currently LIVE + active + unlocked in the feed."
            )
            return
        await update.message.reply_text(f"{symbol} ka 2-minute analysis ho raha hai...")
        result = await asyncio.to_thread(analyze_pair, info)
        if not result.get("candidate"):
            await update.message.reply_text(
                f"No signal for {symbol}: {result.get('reason', 'No setup')}."
            )
            return
        now = datetime.now(timezone.utc).timestamp()
        entry_epoch = (int(now) // 120 + 1) * 120
        if entry_epoch - now < 8:
            entry_epoch += 120
        entry = datetime.fromtimestamp(entry_epoch, timezone.utc).astimezone(PKT)
        expiry = datetime.fromtimestamp(entry_epoch + 120, timezone.utc).astimezone(PKT)
        await update.message.reply_text(
            f"QUOTEX OTC SIGNAL\n\nPair: {symbol}\n"
            f"Direction: {result['direction']}\nConfirmations: {result['score']}/5\n"
            f"RSI(14): {result['rsi']:.1f}\n"
            f"Entry: {entry.strftime('%I:%M:%S %p')} PKT\n"
            f"Expiry: {expiry.strftime('%I:%M:%S %p')} PKT\n"
            "Verify the Quotex chart before any demo test; no accuracy guarantee."
        )
    except OTCFeedError as exc:
        await update.message.reply_text(f"Signal nahi bheja gaya: {exc}")
    except Exception:
        log.exception("Single-pair analysis failed")
        await update.message.reply_text("Unexpected error. Railway Logs check karein.")


def main() -> None:
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("pairs", pairs_command))
    app.add_handler(CommandHandler("scan", scan_command))
    app.add_handler(CommandHandler("signal", signal_command))
    log.info("Quotex OTC live-15 scanner starting")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
