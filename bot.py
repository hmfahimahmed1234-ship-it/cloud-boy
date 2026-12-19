import os
import asyncio
import logging
import threading
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("signal-bot")

TOKEN = os.environ["BOT_TOKEN"]
TZ = ZoneInfo("Asia/Dhaka")
THRESHOLD = float(os.getenv("THRESHOLD", "2.0"))  # বাড়ালে সিগন্যাল কম কিন্তু শক্তিশালী
PAYOUT = float(os.getenv("PAYOUT", "0.85"))       # Quotex payout (৮৫% ধরা হয়েছে)

PAIRS = {
    "EURUSD": "EURUSD=X", "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X", "USDCAD": "USDCAD=X", "USDCHF": "USDCHF=X",
    "EURJPY": "EURJPY=X", "GBPJPY": "GBPJPY=X",
    "BTCUSD": "BTC-USD", "ETHUSD": "ETH-USD",  # ক্রিপ্টো উইকএন্ডেও চলে
}

# ---------- Render এর জন্য ছোট ওয়েব সার্ভার ----------
web = Flask(__name__)


@web.route("/")
def home():
    return "Signal bot is running"


def run_web():
    web.run(host="0.0.0.0", port=int(os.getenv("PORT", "10000")))


# ---------- ডেটা ----------
def fetch(ticker: str, period: str = "5d") -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period, interval="1m")
    if df.empty:
        return df
    return df[["Open", "High", "Low", "Close"]].dropna()


# ---------- ইন্ডিকেটর ও স্কোর ----------
def score_series(df: pd.DataFrame):
    c, h, l = df["Close"], df["High"], df["Low"]
    e9 = c.ewm(span=9, adjust=False).mean()
    e21 = c.ewm(span=21, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50)
    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    up, lo = ma + 2 * sd, ma - 2 * sd
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    k = 100 * (c - ll) / (hh - ll).replace(0, np.nan)

    s = (
        np.where(e9 > e21, 1, -1)
        + np.where(hist > 0, 1, -1)
        + np.where(rsi < 30, 1.5, np.where(rsi > 70, -1.5, 0))
        + np.where(c < lo, 1, np.where(c > up, -1, 0))
        + np.where(k < 20, 0.5, np.where(k > 80, -0.5, 0))
    )
    out = pd.Series(s, index=df.index, dtype=float)
    out.iloc[:30] = np.nan
    return out, rsi


def combine(df1: pd.DataFrame) -> pd.DataFrame:
    """1m, 5m, 15m চার্টের স্কোর একসাথে (শুধু সম্পূর্ণ হওয়া ক্যান্ডেল ব্যবহার হয়)।"""
    s1, rsi = score_series(df1)
    cols = {"s1": s1, "rsi": rsi}
    for name, rule in (("s5", "5min"), ("s15", "15min")):
        r = df1.resample(rule).agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        ).dropna()
        s = score_series(r)[0].shift(1)
        cols[name] = s.reindex(df1.index, method="ffill")
    f = pd.DataFrame(cols)
    f["total"] = 0.5 * f["s1"] + 0.3 * f["s5"] + 0.2 * f["s15"]
    return f


def decide(f: pd.DataFrame) -> np.ndarray:
    t, s5, s15 = f["total"], f["s5"], f["s15"]
    call = (t >= THRESHOLD) & (s5 > -2) & (s15 > -2)  # বড় টাইমফ্রেম বিপরীতে থাকলে ট্রেড নয়
    put = (t <= -THRESHOLD) & (s5 < 2) & (s15 < 2)
    return np.where(call, 1, np.where(put, -1, 0))


# ---------- সিগন্যাল ----------
async def make_signal(sym: str):
    df = await asyncio.to_thread(fetch, PAIRS[sym], "5d")
    if df.empty:
        return "ডেটা পাওয়া যায়নি"
    df = df.iloc[:-1]  # চলমান (অসম্পূর্ণ) ক্যান্ডেল বাদ
    now = pd.Timestamp.now(tz="UTC")
    if (now - df.index[-1]).total_seconds() > 600:
        return "মার্কেট বন্ধ বা ডেটা পুরনো"
    f = combine(df)
    row = f.iloc[-1]
    entry = (df.index[-1] + pd.Timedelta(minutes=1)).astimezone(TZ)
    return {
        "sym": sym, "dir": int(decide(f.iloc[[-1]])[0]), "entry": entry,
        "total": row["total"], "s1": row["s1"], "s5": row["s5"],
        "s15": row["s15"], "rsi": row["rsi"],
        "stale": (now - entry.astimezone(ZoneInfo("UTC"))).total_seconds() > 25,
    }


def fmt(r: dict) -> str:
    tag = "🟢 CALL (UP ↑)" if r["dir"] == 1 else "🔴 PUT (DOWN ↓)"
    return (
        f"📊 {r['sym']}\n{tag}\n"
        f"⏱ এক্সপায়ারি: ১ মিনিট\n"
        f"🕒 এন্ট্রি: {r['entry']:%H:%M}:00 (বাংলাদেশ সময়)\n"
        f"📈 স্কোর: {r['total']:+.2f}  (1m {r['s1']:+.1f} | 5m {r['s5']:+.1f} | 15m {r['s15']:+.1f})\n"
        f"RSI(1m): {r['rsi']:.0f}\n"
        f"⚠️ এটি সম্ভাবনা, নিশ্চয়তা নয়।"
    )


# ---------- কমান্ড ----------
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "স্বাগতম! কমান্ড:\n"
        "/signal EURUSD – একটি পেয়ারের সিগন্যাল\n"
        "/signal – সব পেয়ার স্ক্যান\n"
        "/auto on | off – প্রতি মিনিটে অটো সিগন্যাল\n"
        "/backtest EURUSD – গত ৭ দিনে স্ট্র্যাটেজির আসল উইন রেট\n"
        "/pairs – পেয়ার তালিকা\n\n"
        "⚠️ ট্রেডিংয়ে ক্ষতির ঝুঁকি আছে। আগে /backtest দেখুন ও ডেমো অ্যাকাউন্টে টেস্ট করুন।"
    )


async def pairs(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(", ".join(PAIRS))


async def signal(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if ctx.args:
        sym = ctx.args[0].upper()
        if sym not in PAIRS:
            return await update.message.reply_text("পেয়ার পাওয়া যায়নি। /pairs দেখুন।")
        r = await make_signal(sym)
        if isinstance(r, str):
            return await update.message.reply_text(r)
        if r["dir"] == 0:
            return await update.message.reply_text(
                f"{sym}: ⏸ এখন ট্রেড নয় (স্কোর {r['total']:+.2f})"
            )
        return await update.message.reply_text(fmt(r))

    await update.message.reply_text("স্ক্যান করছি...")
    found = False
    for sym in PAIRS:
        r = await make_signal(sym)
        if isinstance(r, dict) and r["dir"] != 0:
            found = True
            await update.message.reply_text(fmt(r))
    if not found:
        await update.message.reply_text("⏸ এখন কোনো শক্তিশালী সিগন্যাল নেই।")


async def auto(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    subs = ctx.application.bot_data.setdefault("subs", set())
    on = bool(ctx.args) and ctx.args[0].lower() == "on"
    if on:
        subs.add(update.effective_chat.id)
        await update.message.reply_text("✅ অটো সিগন্যাল চালু।")
    else:
        subs.discard(update.effective_chat.id)
        await update.message.reply_text("⛔ অটো সিগন্যাল বন্ধ।")


async def backtest(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    sym = (ctx.args[0].upper() if ctx.args else "EURUSD")
    if sym not in PAIRS:
        return await update.message.reply_text("পেয়ার পাওয়া যায়নি।")
    await update.message.reply_text("ব্যাকটেস্ট চলছে...")
    df = await asyncio.to_thread(fetch, PAIRS[sym], "7d")
    if len(df) < 200:
        return await update.message.reply_text("পর্যাপ্ত ডেটা নেই (মার্কেট বন্ধ হতে পারে)।")
    df = df.iloc[:-1]
    sig = pd.Series(decide(combine(df)), index=df.index)
    c = df["Close"]
    nxt = c.shift(-1)
    valid = (sig != 0) & nxt.notna() & (nxt != c)
    win = ((sig == 1) & (nxt > c)) | ((sig == -1) & (nxt < c))
    n, w = int(valid.sum()), int((win & valid).sum())
    if n == 0:
        return await update.message.reply_text("এই সময়ে কোনো ট্রেড সিগন্যাল হয়নি।")
    rate = w / n * 100
    be = 100 / (1 + PAYOUT)
    verdict = "✅ ব্রেকইভেনের উপরে" if rate > be else "❌ ব্রেকইভেনের নিচে (দীর্ঘমেয়াদে লস)"
    await update.message.reply_text(
        f"📊 {sym} – গত ৭ দিন (১ মিনিট এক্সপায়ারি)\n"
        f"মোট সিগন্যাল: {n}\nউইন: {w} | লস: {n - w}\n"
        f"উইন রেট: {rate:.1f}%\n"
        f"ব্রেকইভেন ({PAYOUT*100:.0f}% payout): {be:.1f}%\n{verdict}\n\n"
        f"নোট: Yahoo ডেটা Quotex এর দামের সাথে হুবহু মেলে না।"
    )


# ---------- অটো স্ক্যান (প্রতি মিনিটের শুরুতে) ----------
async def scan(ctx: ContextTypes.DEFAULT_TYPE):
    subs = ctx.application.bot_data.get("subs", set())
    if not subs:
        return
    for sym in PAIRS:
        try:
            r = await make_signal(sym)
        except Exception as e:  # নেটওয়ার্ক/ডেটা এরর
            log.warning("scan %s failed: %s", sym, e)
            continue
        if isinstance(r, dict) and r["dir"] != 0 and not r["stale"]:
            for chat in list(subs):
                await ctx.bot.send_message(chat, fmt(r))


def main():
    threading.Thread(target=run_web, daemon=True).start()
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("pairs", pairs))
    app.add_handler(CommandHandler("signal", signal))
    app.add_handler(CommandHandler("auto", auto))
    app.add_handler(CommandHandler("backtest", backtest))
    first = (60 - pd.Timestamp.now().second) + 2
    app.job_queue.run_repeating(scan, interval=60, first=first)
    app.run_polling()


if __name__ == "__main__":
    main()
