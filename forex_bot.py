"""
Forex strategy-picker bot
-------------------------
For each pair: walk-forward backtest several strategies (optimize on the older
70% of data, validate on the newest 30%), pick the best out-of-sample strategy,
and send a trade setup (entry / SL / TP) to Telegram when it fires.

Setup:
  pip install yfinance pandas numpy requests
  export TG_TOKEN="123456:ABC..."     # from @BotFather
  export TG_CHAT_ID="123456789"       # from @userinfobot or your channel id
  python forex_bot.py            # runs hourly forever
  python forex_bot.py --once     # single scan
  python forex_bot.py --dry      # print instead of sending

Not financial advice. Backtests don't guarantee future results.
"""
import os, sys, time, json, itertools, logging
import numpy as np
import pandas as pd
import requests
import yfinance as yf

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "EURJPY", "GBPJPY"]
INTERVAL, PERIOD = "1h", "730d"
BARS_PER_YEAR = 24 * 252
COST = 0.00008          # per position change, as fraction of price (~spread+slippage)
TRAIN_FRAC = 0.7
MIN_TRADES, MIN_PF = 10, 1.2   # out-of-sample qualification
SL_ATR, TP_ATR = 1.5, 3.0
SEND_ALL = False        # True = also send current open positions, not just fresh entries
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
    """Build a position series from entry/exit events."""
    p = pd.Series(np.nan, index=long_e.index)
    p[flat] = 0
    p[long_e] = 1
    p[short_e] = -1
    return p.ffill().fillna(0)


# ---------- strategies: each returns position series (+1 / 0 / -1) ----------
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
    ret = pos.shift().fillna(0) * df.close.pct_change().fillna(0)
    ret -= pos.diff().abs().fillna(0) * COST
    gains, losses = ret[ret > 0].sum(), -ret[ret < 0].sum()
    eq = (1 + ret).cumprod()
    entries = ((pos != 0) & (pos != pos.shift())).sum()
    return {
        "sharpe": ret.mean() / ret.std() * np.sqrt(BARS_PER_YEAR) if ret.std() > 0 else 0,
        "pf": gains / losses if losses > 0 else (np.inf if gains > 0 else 0),
        "ret": eq.iloc[-1] - 1,
        "dd": (eq / eq.cummax() - 1).min(),
        "trades": int(entries),
    }


def best_for_pair(df):
    split = df.index[int(len(df) * TRAIN_FRAC)]
    best = None
    for name, (fn, grid) in STRATEGIES.items():
        # 1) optimize params on train only
        cand = None
        for params in grid:
            pos = fn(df, *params)
            tr = backtest(df[df.index < split], pos)
            if tr["trades"] >= MIN_TRADES and (cand is None or tr["sharpe"] > cand[0]["sharpe"]):
                cand = (tr, params, pos)
        if cand is None:
            continue
        # 2) validate on unseen test data
        _, params, pos = cand
        te = backtest(df[df.index >= split], pos)
        if te["trades"] < MIN_TRADES or te["pf"] < MIN_PF or te["sharpe"] <= 0:
            continue
        if best is None or te["sharpe"] > best["test"]["sharpe"]:
            best = {"name": name, "params": params, "test": te, "train": cand[0], "pos": pos}
    return best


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
    return (f"<b>{'🟢 BUY' if cur == 1 else '🔴 SELL'} {pair}</b> ({INTERVAL})\n"
            f"Strategy: {best['name']} {best['params']}\n"
            f"Entry: {price:.{dp}f}\nSL: {sl:.{dp}f}\nTP: {tp:.{dp}f}  (RR 1:{TP_ATR / SL_ATR:.1f})\n\n"
            f"<i>Out-of-sample: PF {t['pf']:.2f} | Sharpe {t['sharpe']:.2f} | "
            f"Return {t['ret']:.1%} | MaxDD {t['dd']:.1%} | {t['trades']} trades</i>")


def send(text, dry=False):
    if dry or not (TOKEN and CHAT):
        print(text.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", ""), "\n")
        return
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      json={"chat_id": CHAT, "text": text, "parse_mode": "HTML"}, timeout=15)
    if not r.ok:
        log.warning("Telegram error: %s", r.text)


def scan(dry=False):
    sent = json.load(open(STATE_FILE)) if os.path.exists(STATE_FILE) else {}
    for pair in PAIRS:
        try:
            df = load(pair)
            if df is None or len(df) < 1000:
                log.info("%s: not enough data", pair); continue
            best = best_for_pair(df)
            if not best:
                log.info("%s: no strategy passed validation", pair); continue
            msg = build_setup(pair, df, best)
            key = f"{pair}|{df.index[-1]}"
            if msg and sent.get(pair) != key:
                send(msg, dry); sent[pair] = key
            else:
                log.info("%s: best=%s, no fresh signal", pair, best["name"])
        except Exception as e:
            log.exception("%s failed: %s", pair, e)
    json.dump(sent, open(STATE_FILE, "w"))


if __name__ == "__main__":
    once, dry = "--once" in sys.argv, "--dry" in sys.argv
    while True:
        scan(dry)
        if once:
            break
        time.sleep(SCAN_EVERY_SEC)
