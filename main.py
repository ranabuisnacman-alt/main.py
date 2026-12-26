import os
import logging
import requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes
)

# API KEYS
BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TWELVE_DATA_KEY = os.getenv("TWELVE_DATA_KEY")

# SETTINGS
TZ = ZoneInfo("Asia/Karachi")
TIMEFRAME = "1min"

PAIRS = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "AUD/USD",
    "USD/CAD",
    "USD/CHF",
    "NZD/USD"
]

logging.basicConfig(level=logging.INFO)


def get_market_data(symbol):
    url = "https://api.twelvedata.com/time_series"

    params = {
        "symbol": symbol,
        "interval": TIMEFRAME,
        "outputsize": 80,
        "apikey": TWELVE_DATA_KEY
    }

    response = requests.get(
        url,
        params=params,
        timeout=20
    )

    response.raise_for_status()
    data = response.json()

    if "values" not in data:
        raise ValueError(
            data.get("message", "Market data unavailable")
        )

    candles = list(reversed(data["values"]))

    return [float(x["close"]) for x in candles]


def calculate_ema(values, period):
    multiplier = 2 / (period + 1)
    result = values[0]

    for price in values[1:]:
        result = (
            price * multiplier
            + result * (1 - multiplier)
        )

    return result


def calculate_rsi(values, period=14):
    changes = [
        values[i] - values[i - 1]
        for i in range(1, len(values))
    ]

    recent = changes[-period:]

    gains = sum(
        x for x in recent if x > 0
    ) / period

    losses = sum(
        -x for x in recent if x < 0
    ) / period

    if losses == 0:
        return 100

    rs = gains / losses

    return 100 - (100 / (1 + rs))


def analyze_market(symbol):
    prices = get_market_data(symbol)

    if len(prices) < 60:
        return None

    ema9 = calculate_ema(prices[-40:], 9)
    ema21 = calculate_ema(prices[-60:], 21)

    rsi = calculate_rsi(prices)

    if ema9 > ema21 and 52 <= rsi <= 68:
        return {
            "pair": symbol,
            "direction": "CALL",
            "rsi": rsi,
            "price": prices[-1]
        }

    if ema9 < ema21 and 32 <= rsi <= 48:
        return {
            "pair": symbol,
            "direction": "PUT",
            "rsi": rsi,
            "price": prices[-1]
      }    

    return None


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "WELCOME TO TRADING SIGNAL BOT\n\n"
        "Market: REAL FOREX\n"
        "Timeframe: 1 Minute\n"
        "OTC: OFF\n\n"
        "Signal ke liye /signal bhejein."
    )


async def help_command(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    await update.message.reply_text(
        "/start - Start Bot\n"
        "/signal - Get Trading Signal\n"
        "/help - Help"
    )


async def signal(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE
):
    msg = await update.message.reply_text(
        "Scanning Real Forex Markets...\nPlease wait."
    )

    results = []
    errors = []

    for pair in PAIRS:
        try:
            result = analyze_market(pair)

            if result:
                results.append(result)

        except Exception as error:
            logging.warning("%s: %s", pair, error)
            errors.append(pair)

    if not results:
        await msg.edit_text(
            "NO STRONG SIGNAL FOUND\n\n"
            "Abhi market mein suitable setup nahi mila.\n"
            "Baad mein /signal dobara bhejein."
            + (
                "\nData unavailable: " + ", ".join(errors)
                if errors else ""
            )
        )
        return

    best = max(
        results,
        key=lambda x: abs(x["rsi"] - 50)
    )

    now = datetime.now(TZ)

    entry = (
        now.replace(second=0, microsecond=0)
        + timedelta(minutes=1)
    )

    expiry = entry + timedelta(minutes=1)

    message = (
        "TRADING SIGNAL\n\n"
        f"PAIR: {best['pair']}\n"
        f"DIRECTION: {best['direction']}\n"
        "MARKET: REAL FOREX\n"
        "TIMEFRAME: 1 MINUTE\n\n"
        f"ENTRY: {entry.strftime('%I:%M:%S %p')} PKT\n"
        f"EXPIRY: {expiry.strftime('%I:%M:%S %p')} PKT\n\n"
        f"PRICE: {best['price']}\n"
        f"RSI: {best['rsi']:.1f}\n\n"
        "Strategy: EMA 9/21 + RSI\n"
        "Risk management zaroor use karein.\n"
        "Signal guaranteed nahi hai."
    )

    await msg.edit_text(message)


def main():
    if not BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN missing")

    if not TWELVE_DATA_KEY:
        raise ValueError("TWELVE_DATA_KEY missing")

    app = Application.builder().token(
        BOT_TOKEN
    ).build()

    app.add_handler(
        CommandHandler("start", start)
    )

    app.add_handler(
        CommandHandler("help", help_command)
    )

    app.add_handler(
        CommandHandler("signal", signal)
    )

    print("TRADING BOT STARTED")

    app.run_polling()


if __name__ == "__main__":
    main()