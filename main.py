import os
import re
import asyncio
import logging
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import requests
import pandas as pd
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

# Railway Variables:
# OTC_BOT_TOKEN = your new Telegram bot token
# OTC_API_KEY   = your OTCFeed API key (already saved)
BOT_TOKEN = os.getenv("OTC_BOT_TOKEN")
API_KEY = os.getenv("OTC_API_KEY")
API_BASE = "https://otcfeed.com"
PKT = ZoneInfo("Asia/Karachi")

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    level=logging.INFO
)
# httpx logs request URLs, which contain the bot token
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("quotex-otc-bot")

if not BOT_TOKEN:
    raise RuntimeError("Missing Railway variable: OTC_BOT_TOKEN")
if not API_KEY:
    raise RuntimeError("Missing Railway variable: OTC_API_KEY")


class OTCFeedError(Exception):
    pass


def api_get(path: str, params: dict | None = None) -> dict:
    """Call OTCFeed from the server; never expose the API key to Telegram."""
    try:
        response = requests.get(
            f"{API_BASE}{path}",
            params=params or {},
            headers={"Authorization": f"Bearer {API_KEY}"},
            timeout=15,
        )
    except requests.RequestException as exc:
        raise OTCFeedError(f"OTCFeed connection failed: {exc}") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise OTCFeedError(f"OTCFeed returned a non-JSON response (HTTP {response.status_code}).") from exc

    if not response.ok or payload.get("ok") is False:
        code = payload.get("code", "api_error")
        message = payload.get("error", response.text[:250])
        raise OTCFeedError(f"OTCFeed HTTP {response.status_code} ({code}): {message}")

    return payload


def get_quotex_otc_symbol(symbol: str) -> dict:
    """Validate the symbol against OTCFeed's Quotex symbol directory."""
    payload = api_get("/v1/symbols")
    wanted = symbol.upper().strip()
    for item in payload.get("symbols", []):
        if (
            str(item.get("symbol", "")).upper() == wanted
            and str(item.get("broker", "")).lower() == "quotex"
            and wanted.endswith("_OTC")
        ):
            if item.get("locked") is True:
                raise OTCFeedError(
                    f"{wanted} is locked by the current OTCFeed plan. Free access is limited to 5 different pairs per day."
                )
            return item
    raise OTCFeedError(
        f"{wanted} was not found in the available Quotex OTC symbols. Use /pairs to see available pairs."
    )


def calculate_signal(symbol: str) -> str:
    market = get_quotex_otc_symbol(symbol)
    # OTCFeed symbols are case-sensitive (EURUSD_otc), so use its spelling.
    symbol = market["symbol"]

    status = str(market.get("status", "UNKNOWN")).upper()
    if status != "LIVE":
        raise OTCFeedError(
            f"{symbol} is not confirmed LIVE right now (feed status: {status}). No signal sent."
        )

    if market.get("live") is False:
        raise OTCFeedError(f"{symbol} has no price update in the last 30 seconds. No signal sent.")

    payload = api_get(
        "/v1/candles",
        {"symbol": symbol, "broker": "quotex", "tf": "2m", "limit": 100},
    )
    candles = payload.get("candles", [])
    candles = [c for c in candles if c.get("complete") is True]

    if len(candles) < 35:
        raise OTCFeedError(
            f"Not enough completed 2-minute candles for {symbol} (received {len(candles)})."
        )

    df = pd.DataFrame(candles).sort_values("time").drop_duplicates("time")
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])

    if len(df) < 35:
        raise OTCFeedError("Not enough clean candle data. No signal sent.")

    now_utc = datetime.now(timezone.utc).timestamp()
    last = df.iloc[-1]
    candle_age = now_utc - float(last["time"])
    if candle_age > 240 or candle_age < 0:
        raise OTCFeedError(
            f"Latest completed candle is stale ({int(max(candle_age, 0))} seconds old). No signal sent."
        )

    close = df["close"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    latest_rsi = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0

    # Require trend alignment, candle direction, and RSI confirmation.
    prev = df.iloc[-2]
    bullish = (
        float(ema9.iloc[-1]) > float(ema21.iloc[-1])
        and float(last["close"]) > float(last["open"])
        and float(last["close"]) > float(prev["close"])
        and 50 <= latest_rsi <= 68
    )
    bearish = (
        float(ema9.iloc[-1]) < float(ema21.iloc[-1])
        and float(last["close"]) < float(last["open"])
        and float(last["close"]) < float(prev["close"])
        and 32 <= latest_rsi <= 50
    )

    if bullish:
        direction = "CALL"
    elif bearish:
        direction = "PUT"
    else:
        raise OTCFeedError(
            f"No clear setup for {symbol}. Trend/RSI confirmation is mixed; no signal sent."
        )

    # Next 2-minute UTC boundary; show in Pakistan time.
    entry_epoch = (int(now_utc) // 120 + 1) * 120
    entry_time = datetime.fromtimestamp(entry_epoch, timezone.utc).astimezone(PKT)
    expiry_time = datetime.fromtimestamp(entry_epoch + 120, timezone.utc).astimezone(PKT)

    payout = market.get("payout")
    payout_text = (
        f"{payout.get('value')}%" if isinstance(payout, dict) and payout.get("value") is not None
        else "not supplied by current API plan"
    )

    return (
        "📊 QUOTEX OTC SIGNAL\n\n"
        f"Pair: {symbol}\n"
        f"Direction: {direction}\n"
        "Chart timeframe: 2 Minutes\n"
        "Trade duration: 2 Minutes\n"
        f"Entry time: {entry_time.strftime('%I:%M:%S %p')} PKT\n"
        f"Expiry time: {expiry_time.strftime('%I:%M:%S %p')} PKT\n"
        f"RSI(14): {latest_rsi:.1f}\n"
        f"OTCFeed status: {status}\n"
        f"Payout: {payout_text}\n\n"
        "Note: This is an indicator-based setup, not a guaranteed result. "
        "Check the Quotex chart at entry; skip if the price/feed has changed."
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Assalam-o-Alaikum! Quotex OTC Signal Bot connected.\n\n"
        "Commands:\n"
        "/pairs - available Quotex OTC pairs\n"
        "/signal EURUSD_otc - analyze one OTC pair\n"
        "/help - show help\n\n"
        "Signals are generated only when the feed reports LIVE data and the setup passes filters."
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Use:\n"
        "/pairs\n"
        "/signal EURUSD_otc\n\n"
        "Only Quotex OTC symbols ending in _otc are accepted. "
        "The bot uses completed 2-minute candles and does not force a signal when conditions are unclear."
    )


async def pairs(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    try:
        payload = await asyncio.to_thread(api_get, "/v1/symbols")
        available = []
        for item in payload.get("symbols", []):
            sym = str(item.get("symbol", ""))
            if (
                str(item.get("broker", "")).lower() == "quotex"
                and sym.lower().endswith("_otc")
                and item.get("locked") is not True
            ):
                available.append(f"• {sym} — {item.get('status', 'UNKNOWN')}")
        if not available:
            msg = "No unlocked Quotex OTC pairs were returned for this API key."
        else:
            msg = "Available Quotex OTC pairs:\n\n" + "\n".join(available[:80])
        await update.message.reply_text(msg)
    except OTCFeedError as exc:
        await update.message.reply_text(f"API error: {exc}")


async def signal(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Example: /signal EURUSD_otc")
        return

    symbol = context.args[0].upper().strip()
    if not re.fullmatch(r"[A-Z0-9]+_OTC", symbol):
        await update.message.reply_text("Please enter a valid OTC symbol, e.g. /signal EURUSD_otc")
        return

    await update.message.reply_text(f"{symbol} ka 2-minute chart analyze ho raha hai...")
    try:
        result = await asyncio.to_thread(calculate_signal, symbol)
        await update.message.reply_text(result)
    except OTCFeedError as exc:
        await update.message.reply_text(f"Signal nahi bheja gaya:\n{exc}")
    except Exception:
        log.exception("Unexpected signal error")
        await update.message.reply_text("Unexpected error. Railway Logs check karein; koi signal issue nahi kiya gaya.")


def main() -> None:
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("pairs", pairs))
    app.add_handler(CommandHandler("signal", signal))
    log.info("Quotex OTC Telegram bot is starting")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
