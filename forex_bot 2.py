"""
Forex strategy-picker bot (v2)
------------------------------
For each pair: walk-forward backtest several strategies (optimize on the older
70% of data, validate on the newest 30%), pick the best out-of-sample strategy,
and send a trade setup + chart to Telegram when it fires.
Also sends a "bot is running" status report daily and on every manual run.

pip install yfinance pandas numpy requests matplotlib
Env vars: TG_TOKEN, TG_CHAT_ID
Run: python forex_bot.py [--once] [--dry]

Not financial advice. Backtests don't guarantee future results.
"""
import os, sys, io, time, json, itertools, logging
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "GBPJPY"]
INTERVAL, PERIOD = "1h", "730d"
BARS_PER_YEAR = 24 * 252
COST = 0.00008
TRAIN_FRAC = 0.7
MIN_TRADES, MIN_PF = 10, 1.2
SL_ATR, TP_ATR = 1.5, 3.0
SEND_ALL = False
HEARTBEAT_HOUR_UTC = 7          # daily status message hour (UTC)
SCAN_EVERY_SEC = 3600
STATE_FILE = "sent_state.json"

TOKEN, CHAT = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("bot")


# ---------- data ----------
def load(pair):
    df = yf.download(f"{pair}=X", period=PERIOD, interval=INTERVAL,
                     progress=False, auto_adjust=True)
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    df = df[["open", "high", "low", "close"]].dropna()
    return df.iloc[:-1]  # drop the still-forming candle


# ---------- indicators ----------
def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))

def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()

def state(long_e, short_e, flat):
    p = pd.Series(np.nan, index=long_e.index)
    p[flat] = 0
    p[long_e] = 1
    p[short_e] = -1
    return p.ffill().fillna(0)


# ---------- strategies ----------
def ema_cross(df, fast, slow):
    return np.sign(ema(df.close, fast) - ema(df.close, slow))

def macd(df, fast, slow, sig):
    m = ema(df.close, fast) - ema(df.close, slow)
    return np.sign(m - ema(m, sig))

def rsi_reversion(df, n, lo):
    r = rsi(df.close, n)
    flat = ((r >= 50) & (r.shift() < 50)) | ((r <= 50) & (r.shift() > 50))
    return state(r < lo, r > 100 - lo, flat)

def bollinger_reversion(df, n, k):
    z = (df.close - df.close.rolling(n).mean()) / df.close.rolling(n).std()
    flat = ((z >= 0) & (z.shift() < 0)) | ((z <= 0) & (z.shift() > 0))
    return state(z < -k, z > k, flat)

def donchian(df, n):
    hi, lo = df.high.rolling(n).max().shift(), df.low.rolling(n).min().shift()
    return state(df.close > hi, df.close < lo, pd.Series(False, index=df.index))

STRATEGIES = {
    "EMA Cross":      (ema_cross, [(f, s) for f in (8, 12, 20) for s in (26, 50, 100)]),
    "MACD":           (macd, [(12, 26, 9), (8, 21, 5), (19, 39, 9)]),
    "RSI Reversion":  (rsi_reversion, list(itertools.product((7, 14, 21), (20, 25, 30)))),
    "Bollinger Rev.": (bollinger_reversion, list(itertools.product((20, 30, 50), (2.0, 2.5, 3.0)))),
    "Donchian Break": (donchian, [(n,) for n in (20, 40, 60, 100)]),
}


# ---------- backtest ----------
def backtest(df, pos):
    pos = pos.reindex(df.index).fillna(0)
    held = pos.shift().fillna(0)
    ret = held * df.close.pct_change().fillna(0)
    ret -= pos.diff().abs().fillna(0) * COST
    gains, losses = ret[ret > 0].sum(), -ret[ret < 0].sum()
    eq = (1 + ret).cumprod()
    entries = ((pos != 0) & (pos != pos.shift())).sum()
    # win rate per trade
    tid = (held != held.shift()).cumsum()
    m = held != 0
    pnl = ret[m].groupby(tid[m]).sum()
    win = float((pnl > 0).mean()) if len(pnl) else 0.0
    return {
        "sharpe": ret.mean() / ret.std() * np.sqrt(BARS_PER_YEAR) if ret.std() > 0 else 0,
        "pf": gains / losses if losses > 0 else (np.inf if gains > 0 else 0),
        "ret": eq.iloc[-1] - 1,
        "dd": (eq / eq.cummax() - 1).min(),
        "trades": int(entries),
        "win": win,
    }


def best_for_pair(df):
    split = df.index[int(len(df) * TRAIN_FRAC)]
    best = None
    for name, (fn, grid) in STRATEGIES.items():
        cand = None
        for params in grid:
            pos = fn(df, *params)
            tr = backtest(df[df.index < split], pos)
            if tr["trades"] >= MIN_TRADES and (cand is None or tr["sharpe"] > cand[0]["sharpe"]):
                cand = (tr, params, pos)
        if cand is None:
            continue
        _, params, pos = cand
        te = backtest(df[df.index >= split], pos)
        if te["trades"] < MIN_TRADES or te["pf"] < MIN_PF or te["sharpe"] <= 0:
            continue
        if best is None or te["sharpe"] > best["test"]["sharpe"]:
            best = {"name": name, "params": params, "test": te, "train": cand[0], "pos": pos}
    return best


# ---------- chart ----------
def make_chart(pair, df, cur, entry, sl, tp, n=100):
    d = df.iloc[-n:]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    bg = "#0e1117"
    fig.patch.set_facecolor(bg); ax.set_facecolor(bg)
    up = (d.close >= d.open).values
    cols = ["#26a69a" if u else "#ef5350" for u in up]
    ax.vlines(x, d.low.values, d.high.values, colors=cols, linewidth=1)
    body = (d.close - d.open).abs().clip(lower=1e-9).values
    ax.bar(x, body, bottom=np.minimum(d.open.values, d.close.values), color=cols, width=0.7)

    dp = 3 if "JPY" in pair else 5
    for val, label, c in ((tp, "TP", "#26a69a"), (entry, "Entry", "#4fc3f7"), (sl, "SL", "#ef5350")):
        ax.hlines(val, -1, len(d) + 0.5, colors=c, linestyles="--", linewidth=1, alpha=0.9)
        ax.text(len(d) + 1.5, val, f"{label} {val:.{dp}f}", color=c, va="center", fontsize=8)

    lo = min(d.low.min(), sl, tp); hi = max(d.high.max(), sl, tp)
    pad = (hi - lo) * 0.05
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-1, len(d) + 14)
    ticks = list(range(0, len(d), 20))
    ax.set_xticks(ticks)
    ax.set_xticklabels([d.index[i].strftime("%d %b %H:%M") for i in ticks], color="#cccccc", fontsize=7)
    ax.tick_params(colors="#cccccc", labelsize=7)
    for s in ax.spines.values():
        s.set_color("#333333")
    ax.set_title(f"{pair} {INTERVAL} - {'BUY' if cur == 1 else 'SELL'} setup", color="white", fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg)
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------- setup + telegram ----------
def build_setup(pair, df, best):
    pos = best["pos"]
    cur, prev = int(pos.iloc[-1]), int(pos.iloc[-2])
    if cur == 0 or (cur == prev and not SEND_ALL):
        return None
    price, a = df.close.iloc[-1], atr(df).iloc[-1]
    dp = 3 if "JPY" in pair else 5
    sl = price - cur * SL_ATR * a
    tp = price + cur * TP_ATR * a
    t = best["test"]
    text = (f"<b>{'🟢 BUY' if cur == 1 else '🔴 SELL'} {pair}</b> ({INTERVAL})\n"
            f"Strategy: {best['name']} {best['params']}\n"
            f"Entry: {price:.{dp}f}\nSL: {sl:.{dp}f}\nTP: {tp:.{dp}f}  (RR 1:{TP_ATR / SL_ATR:.1f})\n\n"
            f"<i>Out-of-sample: Win rate {t['win']:.0%} | PF {t['pf']:.2f} | "
            f"Sharpe {t['sharpe']:.2f} | Return {t['ret']:.1%} | "
            f"MaxDD {t['dd']:.1%} | {t['trades']} trades</i>")
    return {"text": text, "cur": cur, "entry": price, "sl": sl, "tp": tp}


def strip(t):
    for tag in ("<b>", "</b>", "<i>", "</i>"):
        t = t.replace(tag, "")
    return t


def send_text(text, dry=False):
    if dry or not (TOKEN and CHAT):
        print(strip(text), "\n"); return
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      json={"chat_id": CHAT, "text": text, "parse_mode": "HTML"}, timeout=20)
    if not r.ok:
        log.warning("Telegram error: %s", r.text)


def send_photo(buf, caption, pair, dry=False):
    if dry or not (TOKEN and CHAT):
        fn = f"chart_{pair}.png"
        open(fn, "wb").write(buf.getvalue())
        print(strip(caption), f"\n[chart saved: {fn}]\n"); return
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendPhoto",
                      data={"chat_id": CHAT, "caption": caption, "parse_mode": "HTML"},
                      files={"photo": ("chart.png", buf, "image/png")}, timeout=30)
    if not r.ok:
        log.warning("Telegram photo error: %s", r.text)
        send_text(caption, dry)  # fall back to text only


def send_setup(pair, df, setup, dry=False):
    try:
        buf = make_chart(pair, df, setup["cur"], setup["entry"], setup["sl"], setup["tp"])
        send_photo(buf, setup["text"], pair, dry)
    except Exception as e:
        log.exception("chart failed: %s", e)
        send_text(setup["text"], dry)


# ---------- main scan ----------
def scan(dry=False):
    sent = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    lines, n_sent = [], 0
    for pair in PAIRS:
        try:
            df = load(pair)
            if df is None or len(df) < 1000:
                lines.append(f"{pair}: no data"); continue
            best = best_for_pair(df)
            if not best:
                lines.append(f"{pair}: no strategy passed"); continue
            t = best["test"]
            cur = int(best["pos"].iloc[-1])
            status = {1: "long", -1: "short", 0: "flat"}[cur]
            lines.append(f"{pair}: {best['name']} | WR {t['win']:.0%} | PF {t['pf']:.2f} | {status}")
            setup = build_setup(pair, df, best)
            key = f"{pair}|{df.index[-1]}"
            if setup and sent.get(pair) != key:
                send_setup(pair, df, setup, dry); sent[pair] = key; n_sent += 1
        except Exception as e:
            log.exception("%s failed: %s", pair, e)
            lines.append(f"{pair}: error")
    json.dump(sent, open(STATE_FILE, "w"))

    manual = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
    daily = datetime.now(timezone.utc).hour == HEARTBEAT_HOUR_UTC
    if dry or manual or daily:
        now = datetime.now(timezone.utc).strftime("%d %b %H:%M UTC")
        send_text(f"<b>✅ Bot is running</b>\n{now}\n"
                  f"{len(PAIRS)} pairs scanned | {n_sent} new setup(s) sent\n\n"
                  + "\n".join(lines), dry)


if __name__ == "__main__":
    once, dry = "--once" in sys.argv, "--dry" in sys.argv
    while True:
        scan(dry)
        if once:
            break
        time.sleep(SCAN_EVERY_SEC)
