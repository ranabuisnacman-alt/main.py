import os
import logging
import asyncio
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

# ================= CONFIG =================

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TWELVE_DATA_KEY = os.getenv("TWELVE_DATA_KEY")

API_URL = "https://api.twelvedata.com/time_series"

PKT = ZoneInfo("Asia/Karachi")
NY = ZoneInfo("America/New_York")

TIMEFRAME = "1min"
EXPIRY_MINUTES = 2

# 28 Real Forex pairs
PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD",
    "USD/CAD", "USD/CHF", "NZD/USD",

    "EUR/GBP", "EUR/JPY", "EUR/CHF", "EUR/AUD",
    "EUR/CAD", "EUR/NZD",

    "GBP/JPY", "GBP/CHF", "GBP/AUD", "GBP/CAD",
    "GBP/NZD",

    "AUD/JPY", "AUD/NZD", "AUD/CAD", "AUD/CHF",

    "CAD/JPY", "CAD/CHF",

    "NZD/JPY", "NZD/CAD", "NZD/CHF",

    "CHF/JPY"
]

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO
)

# httpx logs request URLs, which contain the bot token
logging.getLogger("httpx").setLevel(logging.WARNING)

# ================= MARKET STATUS =================

def real_market_open():

    now = datetime.now(NY)

    weekday = now.weekday()
    current_time = now.time()

    # Saturday closed
    if weekday == 5:
        return False

    # Sunday opens at 5 PM New York
    if weekday == 6:
        return current_time >= datetime.strptime(
            "17:00", "%H:%M"
        ).time()

    # Friday closes at 5 PM New York
    if weekday == 4:
        return current_time < datetime.strptime(
            "17:00", "%H:%M"
        ).time()

    return True


# ================= GET MARKET DATA =================

def get_pair_data(pair):

    try:
        response = requests.get(
            API_URL,
            params={
                "symbol": pair,
                "interval": TIMEFRAME,
                "outputsize": 100,
                "apikey": TWELVE_DATA_KEY,
                "timezone": "UTC"
            },
            timeout=15
        )

        data = response.json()

        if "values" not in data:
            logging.warning(
                "Data error for %s: %s",
                pair,
                data.get("message", "No candle data")
            )
            return None

        df = pd.DataFrame(data["values"])

        df["datetime"] = pd.to_datetime(
            df["datetime"], utc=True
        )

        for column in ["open", "high", "low", "close"]:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

        df = df.dropna().sort_values("datetime")

        # Use completed candles only
        now_utc = datetime.now(timezone.utc)

        cutoff = pd.Timestamp(
            now_utc - timedelta(seconds=60)
        )

        df = df[df["datetime"] <= cutoff]

        if len(df) < 30:
            return None

        # Reject old data
        latest_candle = df.iloc[-1]["datetime"]

        if (
            pd.Timestamp(now_utc) - latest_candle
        ).total_seconds() > 150:
            return None

        return df.reset_index(drop=True)

    except Exception as error:
        # The message can include the request URL, which contains the API key
        logging.error("%s data error: %s", pair, type(error).__name__)
        return None


# ================= TECHNICAL ANALYSIS =================

def analyze_pair(pair, df):

    try:
        close = df["close"]

        # EMA
        df["EMA9"] = close.ewm(
            span=9, adjust=False
        ).mean()

        df["EMA21"] = close.ewm(
            span=21, adjust=False
        ).mean()

        # RSI using Wilder smoothing
        delta = close.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(
            alpha=1/14,
            adjust=False,
            min_periods=14
        ).mean()

        avg_loss = loss.ewm(
            alpha=1/14,
            adjust=False,
            min_periods=14
        ).mean()

        rs = avg_gain / avg_loss.replace(0, float("nan"))

        df["RSI"] = 100 - (100 / (1 + rs))

        last = df.iloc[-1]
        previous = df.iloc[-2]

        rsi = last["RSI"]

        if pd.isna(rsi):
            return None

        bullish_candle = last["close"] > last["open"]
        bearish_candle = last["close"] < last["open"]

        # CALL conditions
        if (
            last["EMA9"] > last["EMA21"]
            and 52 <= rsi <= 68
            and bullish_candle
            and last["close"] > previous["close"]
        ):

            strength = (
                abs(last["EMA9"] - last["EMA21"])
                / last["close"] * 10000
            ) + abs(rsi - 50)

            return {
                "pair": pair,
                "direction": "CALL",
                "rsi": round(rsi, 2),
                "strength": strength
            }

        # PUT conditions
        if (
            last["EMA9"] < last["EMA21"]
            and 32 <= rsi <= 48
            and bearish_candle
            and last["close"] < previous["close"]
        ):

            strength = (
                abs(last["EMA9"] - last["EMA21"])
                / last["close"] * 10000
            ) + abs(50 - rsi)

            return {
                "pair": pair,
                "direction": "PUT",
                "rsi": round(rsi, 2),
                "strength": strength
            }

        return None

    except Exception as error:
        logging.error(
            "%s analysis error: %s", pair, error
        )
        return None


# ================= SCAN REAL FOREX =================

async def scan_real_market():

    if not real_market_open():
        return None, "MARKET_CLOSED"

    semaphore = asyncio.Semaphore(3)
    missing = []

    async def scan_one(pair):

        async with semaphore:
            df = await asyncio.to_thread(
                get_pair_data, pair
            )

            if df is None:
                missing.append(pair)
                return None

            return analyze_pair(pair, df)

    results = await asyncio.gather(
        *[scan_one(pair) for pair in PAIRS]
    )

    signals = [
        signal for signal in results
        if signal is not None
    ]

    if not signals:
        # Missing data must not look like "the market has no setup"
        if missing:
            return None, "INCOMPLETE_SCAN"
        return None, "NO_SIGNAL"

    # Strongest available signal
    best_signal = max(
        signals,
        key=lambda item: item["strength"]
    )

    return best_signal, "OK"


# ================= TELEGRAM COMMANDS =================

async def start(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    message = (
        "السلام علیکم!\n\n"
        "Quotex Real Forex Signal Bot فعال ہے۔\n\n"
        "📊 مارکیٹ: Real Forex\n"
        "⏱ چارٹ ٹائم فریم: 1 منٹ\n"
        "⏳ ٹریڈ ایکسپائری: 2 منٹ\n"
        "📈 سگنل: CALL / PUT\n\n"
        "سگنل لینے کے لیے /real لکھیں۔\n"
        "OTC اس بوٹ میں شامل نہیں ہے۔"
    )

    await update.message.reply_text(message)


async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    await update.message.reply_text(
        "📌 بوٹ کمانڈز:\n\n"
        "/start - بوٹ شروع کریں\n"
        "/real - Real Forex سگنل حاصل کریں\n"
        "/help - مدد\n\n"
        "صرف Real Forex مارکیٹ اسکین ہوتی ہے۔"
    )


async def real_signal(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):

    status_message = await update.message.reply_text(
        "🔎 Real Forex کے 28 پیئرز اسکین ہو رہے ہیں...\n"
        "براہِ کرم انتظار کریں۔"
    )

    signal, status = await scan_real_market()

    if status == "MARKET_CLOSED":

        await status_message.edit_text(
            "⛔ Real Forex مارکیٹ بند ہے۔\n"
            "مارکیٹ کھلنے پر دوبارہ /real لکھیں۔"
        )
        return

    if status == "INCOMPLETE_SCAN":

        await status_message.edit_text(
            "⚠️ اسکین مکمل نہیں ہوا: تمام 28 پیئرز کا ڈیٹا نہیں ملا۔\n"
            "Twelve Data کے API credits چیک کریں۔"
        )
        return

    if status == "NO_SIGNAL":

        await status_message.edit_text(
            "⚠️ فی الحال کوئی مضبوط سگنل نہیں ملا۔\n"
            "غلط یا کمزور سگنل دینے کے بجائے "
            "مزید انتظار کریں۔"
        )
        return

    # Entry time: next full minute in Pakistan
    now = datetime.now(PKT)

    entry = now.replace(
        second=0,
        microsecond=0
    ) + timedelta(minutes=1)

    expiry = entry + timedelta(
        minutes=EXPIRY_MINUTES
    )

    # Avoid sending a signal with a stale entry time
    if entry <= datetime.now(PKT):
        await status_message.edit_text(
            "⚠️ اسکین میں تاخیر ہوئی۔ دوبارہ /real لکھیں۔"
        )
        return

    message = (
        "📊 QUOTEX REAL FOREX SIGNAL\n\n"
        f"💱 Pair: {signal['pair']}\n"
        f"📈 Direction: {signal['direction']}\n"
        f"⏱ Chart: 1 Minute\n"
        f"⏳ Expiry: 2 Minutes\n\n"
        f"🕒 Entry Time: {entry.strftime('%I:%M:%S %p')}\n"
        f"🕒 Expiry Time: {expiry.strftime('%I:%M:%S %p')}\n"
        f"📉 RSI: {signal['rsi']}\n\n"
        "⚠️ نوٹ: یہ Twelve Data کے مارکیٹ ڈیٹا پر "
        "مبنی تجزیہ ہے، Quotex کا براہِ راست پرائیویٹ "
        "فیڈ نہیں۔ ٹریڈ سے پہلے Quotex چارٹ پر قیمت "
        "اور سمت کی تصدیق کریں۔"
    )

    await status_message.edit_text(message)


# ================= MAIN =================

def main():

    if not BOT_TOKEN:
        raise ValueError(
            "TELEGRAM_BOT_TOKEN environment variable missing"
        )

    if not TWELVE_DATA_KEY:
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
        CommandHandler("real", real_signal)
    )

    logging.info("Real Forex Telegram Bot Started")

    app.run_polling()


if __name__ == "__main__":
    main()
