
import os
import asyncio
import logging
import requests
import pandas as pd

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes
)

# =====================================
# SETTINGS
# =====================================

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
API_KEY = os.getenv("TWELVE_DATA_KEY")

PKT = ZoneInfo("Asia/Karachi")
NY = ZoneInfo("America/New_York")

API_URL = "https://api.twelvedata.com"

PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD",
    "USD/CAD", "USD/CHF", "NZD/USD",

    "EUR/GBP", "EUR/JPY", "EUR/CHF", "EUR/AUD",
    "EUR/CAD", "EUR/NZD",

    "GBP/JPY", "GBP/CHF", "GBP/AUD",
    "GBP/CAD", "GBP/NZD",

    "AUD/JPY", "AUD/NZD", "AUD/CAD", "AUD/CHF",

    "CAD/JPY", "CAD/CHF", "CHF/JPY",

    "NZD/JPY", "NZD/CAD", "NZD/CHF"
]

OUTPUT_SIZE = 80
MAX_CANDLE_AGE_SECONDS = 90
MIN_SECONDS_BEFORE_ENTRY = 20

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

# httpx logs request URLs, which contain the bot token
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


# =====================================
# MARKET HOURS
# =====================================

def forex_market_open():

    now = datetime.now(NY)
    weekday = now.weekday()

    # Saturday: closed
    if weekday == 5:
        return False

    # Sunday: opens at 5 PM New York
    if weekday == 6:
        return now.hour >= 17

    # Friday: closes at 5 PM New York
    if weekday == 4:
        return now.hour < 17

    return True


# =====================================
# FETCH ALL 28 PAIRS
# =====================================

def get_all_candles():

    params = {
        "symbol": ",".join(PAIRS),
        "interval": "1min",
        "outputsize": OUTPUT_SIZE,
        "timezone": "UTC",
        "apikey": API_KEY
    }

    response = requests.get(
        f"{API_URL}/time_series",
        params=params,
        timeout=30
    )

    response.raise_for_status()

    data = response.json()

    if not isinstance(data, dict):
        raise Exception("Invalid API response")

    if data.get("status") == "error":
        raise Exception(
            data.get("message", "Twelve Data API error")
        )

    return data


# =====================================
# VALIDATE AND ANALYZE ONE PAIR
# =====================================

def analyze_pair(pair_data):

    if not isinstance(pair_data, dict):
        raise Exception("Invalid pair response")

    if pair_data.get("status") != "ok":
        raise Exception(
            pair_data.get("message", "Pair data unavailable")
        )

    values = pair_data.get("values")

    if not isinstance(values, list) or len(values) < 30:
        raise Exception("Insufficient candle history")

    df = pd.DataFrame(values)

    required_columns = [
        "datetime", "open", "high", "low", "close"
    ]

    if not all(col in df.columns for col in required_columns):
        raise Exception("Missing candle fields")

    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
        errors="coerce"
    )

    df = df.dropna(
        subset=required_columns
    )

    df = df.sort_values("datetime").reset_index(drop=True)

    if len(df) < 30:
        raise Exception("Not enough valid candles")

    now_utc = datetime.now(timezone.utc)

    # Last fully completed one-minute candle
    current_minute = now_utc.replace(
        second=0,
        microsecond=0
    )

    last_completed_start = (
        current_minute - timedelta(minutes=1)
    )

    df = df[
        df["datetime"] <= last_completed_start
    ].copy()

    if len(df) < 30:
        raise Exception("Not enough completed candles")

    latest = df.iloc[-1]

    # Candle timestamp represents its opening time.
    # Add one minute to get its closing time.
    candle_close_time = (
        latest["datetime"].to_pydatetime()
        + timedelta(minutes=1)
    )

    candle_age = (
        now_utc - candle_close_time
    ).total_seconds()

    if candle_age < 0:
        raise Exception("Candle is not completed")

    if candle_age > MAX_CANDLE_AGE_SECONDS:
        raise Exception("Market data is stale")

    # =================================
    # EMA 9 AND EMA 21
    # =================================

    df["ema9"] = df["close"].ewm(
        span=9,
        adjust=False
    ).mean()

    df["ema21"] = df["close"].ewm(
        span=21,
        adjust=False
    ).mean()

    # =================================
    # RSI - WILDER METHOD
    # =================================

    delta = df["close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14
    ).mean()

    current_gain = avg_gain.iloc[-1]
    current_loss = avg_loss.iloc[-1]

    if pd.isna(current_gain) or pd.isna(current_loss):
        raise Exception("RSI unavailable")

    if current_gain == 0 and current_loss == 0:
        rsi = 50.0

    elif current_loss == 0:
        rsi = 100.0

    elif current_gain == 0:
        rsi = 0.0

    else:
        rs = current_gain / current_loss
        rsi = 100 - (100 / (1 + rs))

    current = df.iloc[-1]
    previous = df.iloc[-2]

    direction = None

    # =================================
    # CALL CONDITIONS
    # =================================

    if (
        current["ema9"] > current["ema21"]
        and 52 <= rsi <= 65
        and current["close"] > current["open"]
        and current["close"] > previous["high"]
    ):
        direction = "CALL"

    # =================================
    # PUT CONDITIONS
    # =================================

    elif (
        current["ema9"] < current["ema21"]
        and 35 <= rsi <= 48
        and current["close"] < current["open"]
        and current["close"] < previous["low"]
    ):
        direction = "PUT"

    if direction is None:
        return None

    return {
        "direction": direction,
        "rsi": round(float(rsi), 2),
        "strength": abs(float(rsi) - 50),
        "candle_time": latest["datetime"]
    }


# =====================================
# SCAN ALL 28 PAIRS
# =====================================

def scan_market():

    if not forex_market_open():
        return None, "MARKET_CLOSED"

    data = get_all_candles()

    signals = []
    failed_pairs = []

    for pair in PAIRS:

        pair_data = data.get(pair)

        try:

            if pair_data is None:
                raise Exception("Pair missing from API response")

            result = analyze_pair(pair_data)

            if result:
                result["pair"] = pair
                signals.append(result)

        except Exception as e:

            logger.warning(
                "%s skipped: %s",
                pair,
                str(e)
            )

            failed_pairs.append(pair)

    # Fail safely if any pair was not checked properly
    if failed_pairs:

        logger.warning(
            "Incomplete scan. Failed pairs: %s",
            ", ".join(failed_pairs)
        )

        return None, "INCOMPLETE_SCAN"

    if not forex_market_open():
        return None, "MARKET_CLOSED"

    if not signals:
        return None, "NO_SIGNAL"

    # Choose strongest qualifying setup
    signals.sort(
        key=lambda item: item["strength"],
        reverse=True
    )

    return signals[0], "OK"


# =====================================
# TELEGRAM START
# =====================================

async def start(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    await update.message.reply_text(
        "Forex Signal Bot Connected!\n\n"
        "Broker: Quotex\n"
        "Market: Real Forex\n"
        "OTC: OFF\n"
        "Timeframe: 1 Minute\n"
        "Expiry: 1 Minute\n\n"
        "Signal ke liye /signal bhejein."
    )


# =====================================
# HELP
# =====================================

async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    await update.message.reply_text(
        "Available Commands:\n\n"
        "/start - Start bot\n"
        "/signal - Scan 28 Forex pairs\n"
        "/help - Help"
    )


# =====================================
# SIGNAL COMMAND
# =====================================

async def signal(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    message = await update.message.reply_text(
        "28 Forex pairs scan ho rahe hain...\n"
        "Please wait."
    )

    try:

        # Run blocking API and analysis work separately
        result, status = await asyncio.to_thread(
            scan_market
        )

        if status == "MARKET_CLOSED":

            await message.edit_text(
                "FOREX MARKET CLOSED\n\n"
                "Real Forex market band hai.\n"
                "Koi signal nahi diya jayega."
            )

            return

        if status == "INCOMPLETE_SCAN":

            await message.edit_text(
                "SCAN INCOMPLETE\n\n"
                "Tamam 28 pairs ka valid data nahi mila.\n"
                "Koi signal nahi diya gaya.\n\n"
                "API credits aur pair availability check karein."
            )

            return

        if status == "NO_SIGNAL":

            await message.edit_text(
                "NO SIGNAL\n\n"
                "Tamam 28 pairs ka scan complete hua.\n"
                "Filhal clear setup nahi mila."
            )

            return

        # Recheck market after scan
        if not forex_market_open():

            await message.edit_text(
                "Market closed.\n"
                "Signal cancel kar diya gaya."
            )

            return

        # =================================
        # ENTRY TIME CHECK
        # =================================

        now = datetime.now(PKT)

        seconds_left = 60 - now.second

        if seconds_left < MIN_SECONDS_BEFORE_ENTRY:

            await message.edit_text(
                "SIGNAL CANCELLED\n\n"
                "Entry ka waqt bohat qareeb hai.\n"
                "Naye minute mein dobara /signal bhejein."
            )

            return

        entry = now.replace(
            second=0,
            microsecond=0
        ) + timedelta(minutes=1)

        expiry = entry + timedelta(minutes=1)

        # Check selected candle has not become too old
        now_utc = datetime.now(timezone.utc)

        candle_close = (
            result["candle_time"].to_pydatetime()
            + timedelta(minutes=1)
        )

        age = (
            now_utc - candle_close
        ).total_seconds()

        if age < 0 or age > MAX_CANDLE_AGE_SECONDS:

            await message.edit_text(
                "SIGNAL CANCELLED\n\n"
                "Selected pair ka data purana ho gaya.\n"
                "Dobara /signal bhejein."
            )

            return

        direction = result["direction"]

        emoji = (
            "🟢" if direction == "CALL"
            else "🔴"
        )

        signal_text = (
            "📊 QUOTEX FOREX SIGNAL\n\n"
            f"Pair: {result['pair']}\n"
            f"Direction: {emoji} {direction}\n"
            "Market: REAL FOREX\n"
            "OTC: OFF\n"
            "Timeframe: 1 Minute\n"
            "Expiry: 1 Minute\n\n"
            f"Entry Time: {entry.strftime('%I:%M:%S %p')} PKT\n"
            f"Expiry Time: {expiry.strftime('%I:%M:%S %p')} PKT\n\n"
            f"RSI: {result['rsi']}\n\n"
            "Data Source: Twelve Data\n"
            "⚠️ Quotex chart par price aur direction "
            "khud confirm karein.\n"
            "Yeh guaranteed signal nahi hai."
        )

        await message.edit_text(signal_text)

    except requests.exceptions.Timeout:

        logger.exception("API timeout")

        await message.edit_text(
            "API TIMEOUT\n\n"
            "Twelve Data se jawab nahi mila.\n"
            "Kuch der baad dobara try karein."
        )

    except requests.exceptions.RequestException:

        logger.exception("API connection error")

        await message.edit_text(
            "API CONNECTION ERROR\n\n"
            "Internet ya Twelve Data API check karein."
        )

    except Exception:

        logger.exception("Unexpected signal error")

        await message.edit_text(
            "SIGNAL SCAN ERROR\n\n"
            "Scan complete nahi ho saka.\n"
            "Railway logs check karein."
        )


# =====================================
# MAIN
# =====================================

def main():

    if not BOT_TOKEN:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN environment variable missing"
        )

    if not API_KEY:
        raise ValueError(
            "TWELVE_DATA_KEY environment variable missing"
        )

    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .build()
    )

    app.add_handler(
        CommandHandler("start", start)
    )

    app.add_handler(
        CommandHandler("help", help_command)
    )

    app.add_handler(
        CommandHandler("signal", signal)
    )

    logger.info("Forex Signal Bot starting...")

    app.run_polling()


if __name__ == "__main__":
    main()
