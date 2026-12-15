"""
Forex swing bot (v3)
--------------------
For each pair on DAILY and 4-HOUR candles: walk-forward backtest 8 strategies
(optimize on the older 70% of data, validate on the newest 30%), pick the best
out-of-sample strategy, and send a setup + chart to Telegram when it fires on a
freshly closed candle. Also sends a status report daily and on manual runs.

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

# timeframe settings
TF = {
    "1d": {"label": "Daily", "delta": pd.Timedelta("1D"), "bpy": 252,     "min_bars": 800},
    "4h": {"label": "4H",    "delta": pd.Timedelta("4h"), "bpy": 252 * 6, "min_bars": 1500},
}
COST = 0.00008              # per position change, fraction of price (~spread+slippage)
TRAIN_FRAC = 0.7
MIN_TRADES = 10
MIN_PF = 1.1                # <-- pass mark (profit factor) on unseen data. Raise to be stricter.
SL_ATR, TP_ATR = 2.0, 4.0   # stop / target in ATRs (RR 1:2)
LOOKBACK = {"1d": 3, "4h": 6}   # catch-up window: ~3 days (daily) / ~24 hours (4H) of closed candles
MAX_PROGRESS = 0.5          # skip a setup if price already moved >50% of the way to TP
HEARTBEAT_HOUR_UTC = 8      # daily status goes out on the first run at/after this hour
SCAN_EVERY_SEC = 3600
STATE_FILE = "sent_state.json"

TOKEN, CHAT = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
# Trade alerts go to this channel AND to you. Status reports go only to you.
CHANNEL = os.getenv("TG_CHANNEL_ID", "-1005692328236")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("bot")


# ---------- data ----------
def _clean(df):
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    return df[["open", "high", "low", "close"]].dropna()


def closed_only(df, delta, now):
    """Keep only fully closed candles."""
    return df[df.index + delta <= now]


def load(pair, now):
    out = {}
    sym = f"{pair}=X"
    # daily
    d = _clean(yf.download(sym, period="max", interval="1d", progress=False, auto_adjust=True))
    if d is not None:
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize().tz_localize("UTC")
        out["1d"] = closed_only(d, TF["1d"]["delta"], now).tail(3000)
    # 4h (built from 1h)
    h = _clean(yf.download(sym, period="730d", interval="1h", progress=False, auto_adjust=True))
    if h is not None:
        idx = pd.DatetimeIndex(h.index)
        h.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        h4 = h.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        out["4h"] = closed_only(h4, TF["4h"]["delta"], now)
    return out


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

def trend_pullback(df, tn, n, thr):
    """Buy dips in an uptrend, sell rallies in a downtrend."""
    e, r = ema(df.close, tn), rsi(df.close, n)
    up, dn = df.close > e, df.close < e
    flat = (up != up.shift()) | ((r >= 60) & (r.shift() < 60)) | ((r <= 40) & (r.shift() > 40))
    return state(up & (r < thr), dn & (r > 100 - thr), flat)

def trend_breakout(df, tn, bn):
    """Only take breakouts that go with the bigger trend."""
    e = ema(df.close, tn)
    hi, lo = df.high.rolling(bn).max().shift(), df.low.rolling(bn).min().shift()
    up = df.close > e
    return state((df.close > hi) & up, (df.close < lo) & ~up, up != up.shift())

def ma_bounce(df, n):
    """Price pulls back to the moving average in a trend and bounces."""
    f, s = ema(df.close, n), ema(df.close, n * 3)
    up = f > s
    long_e = up & (df.low <= f) & (df.close > f)
    short_e = ~up & (df.high >= f) & (df.close < f)
    return state(long_e, short_e, up != up.shift())

STRATEGIES = {
    "EMA Cross":        (ema_cross, [(f, s) for f in (8, 12, 20) for s in (26, 50, 100)]),
    "MACD":             (macd, [(12, 26, 9), (8, 21, 5), (19, 39, 9)]),
    "RSI Reversion":    (rsi_reversion, list(itertools.product((7, 14, 21), (20, 25, 30)))),
    "Bollinger Rev.":   (bollinger_reversion, list(itertools.product((20, 30, 50), (2.0, 2.5, 3.0)))),
    "Donchian Break":   (donchian, [(n,) for n in (20, 40, 60, 100)]),
    "Trend Pullback":   (trend_pullback, list(itertools.product((50, 100, 200), (14,), (30, 35, 40)))),
    "Trend Breakout":   (trend_breakout, list(itertools.product((50, 100, 200), (10, 20, 40)))),
    "MA Bounce":        (ma_bounce, [(n,) for n in (10, 20, 30)]),
}


# ---------- backtest ----------
def backtest(df, pos, bpy):
    pos = pos.reindex(df.index).fillna(0)
    held = pos.shift().fillna(0)
    ret = held * df.close.pct_change().fillna(0)
    ret -= pos.diff().abs().fillna(0) * COST
    gains, losses = ret[ret > 0].sum(), -ret[ret < 0].sum()
    eq = (1 + ret).cumprod()
    entries = ((pos != 0) & (pos != pos.shift())).sum()
    tid = (held != held.shift()).cumsum()
    m = held != 0
    pnl = ret[m].groupby(tid[m]).sum()
    win = float((pnl > 0).mean()) if len(pnl) else 0.0
    return {
        "sharpe": ret.mean() / ret.std() * np.sqrt(bpy) if ret.std() > 0 else 0,
        "pf": gains / losses if losses > 0 else (np.inf if gains > 0 else 0),
        "ret": eq.iloc[-1] - 1,
        "dd": (eq / eq.cummax() - 1).min(),
        "trades": int(entries),
        "win": win,
    }


def best_for_pair(df, bpy):
    split = df.index[int(len(df) * TRAIN_FRAC)]
    best, closest = None, None
    for name, (fn, grid) in STRATEGIES.items():
        cand = None
        for params in grid:
            pos = fn(df, *params)
            tr = backtest(df[df.index < split], pos, bpy)
            if tr["trades"] >= MIN_TRADES and (cand is None or tr["sharpe"] > cand[0]["sharpe"]):
                cand = (tr, params, pos)
        if cand is None:
            continue
        _, params, pos = cand
        te = backtest(df[df.index >= split], pos, bpy)
        rec = {"name": name, "params": params, "test": te, "train": cand[0], "pos": pos}
        if closest is None or te["sharpe"] > closest["test"]["sharpe"]:
            closest = rec
        if te["trades"] < MIN_TRADES or te["pf"] < MIN_PF or te["sharpe"] <= 0:
            continue
        if best is None or te["sharpe"] > best["test"]["sharpe"]:
            best = rec
    return best, closest


# ---------- chart ----------
def make_chart(pair, label, tf, df, cur, entry, sl, tp, n=100):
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
    for val, name, c in ((tp, "TP", "#26a69a"), (entry, "Entry", "#4fc3f7"), (sl, "SL", "#ef5350")):
        ax.hlines(val, -1, len(d) + 0.5, colors=c, linestyles="--", linewidth=1, alpha=0.9)
        ax.text(len(d) + 1.5, val, f"{name} {val:.{dp}f}", color=c, va="center", fontsize=8)

    lo = min(d.low.min(), sl, tp); hi = max(d.high.max(), sl, tp)
    pad = (hi - lo) * 0.05
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-1, len(d) + 14)
    fmt = "%d %b %y" if tf == "1d" else "%d %b %H:%M"
    ticks = list(range(0, len(d), 20))
    ax.set_xticks(ticks)
    ax.set_xticklabels([d.index[i].strftime(fmt) for i in ticks], color="#cccccc", fontsize=7)
    ax.tick_params(colors="#cccccc", labelsize=7)
    for s in ax.spines.values():
        s.set_color("#333333")
    ax.set_title(f"{pair} {label} - {'BUY' if cur == 1 else 'SELL'} setup", color="white", fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg)
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------- setup + telegram ----------
def build_setup(pair, tf, df, best, now):
    """Find the entry that opened the current trade, if it opened within the lookback window."""
    cfg = TF[tf]
    pos = best["pos"].reindex(df.index).fillna(0)
    cur = int(pos.iloc[-1])
    if cur == 0:
        return None
    sig = None
    for i in range(1, LOOKBACK[tf] + 1):
        if len(pos) <= i + 1:
            break
        if int(pos.iloc[-i - 1]) != cur:      # this bar (-i) is where the trade opened
            sig = -i
            break
    if sig is None:
        return None                            # trade opened earlier than the window
    entry = df.close.iloc[sig]
    a = atr(df).iloc[sig]
    sl = entry - cur * SL_ATR * a
    tp = entry + cur * TP_ATR * a
    now_price = df.close.iloc[-1]
    if cur * (now_price - sl) <= 0:
        return None                            # already hit the stop
    if (now_price - entry) / (tp - entry) > MAX_PROGRESS:
        return None                            # price already ran too far, too late
    age_h = (now - (df.index[sig] + cfg["delta"])).total_seconds() / 3600
    age_txt = "just now" if age_h < 1.5 else f"{age_h:.0f}h ago"
    dp = 3 if "JPY" in pair else 5
    t = best["test"]
    text = (f"<b>{'🟢 BUY' if cur == 1 else '🔴 SELL'} {pair}</b> ({cfg['label']} swing)\n"
            f"Strategy: {best['name']} {best['params']}\n"
            f"Signal candle closed: {age_txt}\n"
            f"Entry: {entry:.{dp}f}  (now {now_price:.{dp}f})\n"
            f"SL: {sl:.{dp}f}\nTP: {tp:.{dp}f}  (RR 1:{TP_ATR / SL_ATR:.1f})\n\n"
            f"<i>Out-of-sample: Win rate {t['win']:.0%} | PF {t['pf']:.2f} | "
            f"Sharpe {t['sharpe']:.2f} | Return {t['ret']:.1%} | "
            f"MaxDD {t['dd']:.1%} | {t['trades']} trades</i>")
    return {"text": text, "cur": cur, "entry": entry, "sl": sl, "tp": tp,
            "key": f"{pair}|{tf}|{df.index[sig].isoformat()}"}


def strip(t):
    for tag in ("<b>", "</b>", "<i>", "</i>"):
        t = t.replace(tag, "")
    return t


def send_text(text, dry=False, chat=None):
    chat = chat or CHAT
    if dry or not (TOKEN and chat):
        print(strip(text), "\n"); return
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                      json={"chat_id": chat, "text": text, "parse_mode": "HTML"}, timeout=20)
    if not r.ok:
        log.warning("Telegram error (%s): %s", chat, r.text)


def send_photo(buf, caption, name, dry=False, chat=None):
    chat = chat or CHAT
    if dry or not (TOKEN and chat):
        fn = f"chart_{name}.png"
        open(fn, "wb").write(buf.getvalue())
        print(strip(caption), f"\n[chart saved: {fn}]\n"); return
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendPhoto",
                      data={"chat_id": chat, "caption": caption, "parse_mode": "HTML"},
                      files={"photo": ("chart.png", buf, "image/png")}, timeout=30)
    if not r.ok:
        log.warning("Telegram photo error (%s): %s", chat, r.text)
        send_text(caption, dry, chat)


def send_setup(pair, tf, df, setup, dry=False):
    targets = [t for t in dict.fromkeys([CHANNEL, CHAT]) if t] or [None]
    try:
        data = make_chart(pair, TF[tf]["label"], tf, df, setup["cur"],
                          setup["entry"], setup["sl"], setup["tp"]).getvalue()
    except Exception as e:
        log.exception("chart failed: %s", e)
        data = None
    for t in targets:
        if data:
            send_photo(io.BytesIO(data), setup["text"], f"{pair}_{tf}", dry, t)
        else:
            send_text(setup["text"], dry, t)


# ---------- memory (so nothing is sent twice) ----------
def load_state():
    try:
        st = json.load(open(STATE_FILE))
        if isinstance(st, dict) and "sent" in st:
            return st
    except Exception:
        pass
    return {"sent": {}, "heartbeat": ""}


def save_state(st, now):
    cutoff = (now - pd.Timedelta(days=30)).isoformat()
    st["sent"] = {k: v for k, v in st["sent"].items() if v >= cutoff}
    json.dump(st, open(STATE_FILE, "w"), indent=1)


# ---------- main scan ----------
def scan(dry=False):
    now = pd.Timestamp.now(tz="UTC")
    state_ = load_state()
    lines, n_sent = [], 0
    for pair in PAIRS:
        try:
            data = load(pair, now)
        except Exception as e:
            log.exception("%s data failed: %s", pair, e)
            lines.append(f"⚠️ {pair}: data error"); continue
        for tf, cfg in TF.items():
            tag = f"{pair} {cfg['label']}"
            df = data.get(tf)
            try:
                if df is None or len(df) < cfg["min_bars"]:
                    lines.append(f"⚠️ {tag}: not enough data"); continue
                best, closest = best_for_pair(df, cfg["bpy"])
                if not best:
                    if closest:
                        c = closest["test"]
                        lines.append(f"❌ {tag}: closest = {closest['name']} | WR {c['win']:.0%} | "
                                     f"PF {c['pf']:.2f} | {c['trades']} trades")
                    else:
                        lines.append(f"❌ {tag}: too few trades to test")
                    continue
                t = best["test"]
                cur = int(best["pos"].iloc[-1])
                status = {1: "long", -1: "short", 0: "flat"}[cur]
                lines.append(f"✅ {tag}: {best['name']} | WR {t['win']:.0%} | PF {t['pf']:.2f} | {status}")
                setup = build_setup(pair, tf, df, best, now)
                if setup and setup["key"] not in state_["sent"]:
                    send_setup(pair, tf, df, setup, dry)
                    state_["sent"][setup["key"]] = now.isoformat()
                    n_sent += 1
            except Exception as e:
                log.exception("%s failed: %s", tag, e)
                lines.append(f"⚠️ {tag}: error")

    manual = os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
    today = now.strftime("%Y-%m-%d")
    due = now.hour >= HEARTBEAT_HOUR_UTC and state_.get("heartbeat") != today
    if dry or manual or due:
        stamp = now.strftime("%d %b %H:%M UTC")
        send_text(f"<b>✅ Bot is running</b>\n{stamp}\n"
                  f"{len(PAIRS)} pairs x 2 timeframes | {n_sent} new setup(s) sent\n"
                  f"✅ = passed the test | ❌ = closest miss (needs PF {MIN_PF}+)\n\n"
                  + "\n".join(lines), dry, CHAT)
        if now.hour >= HEARTBEAT_HOUR_UTC:
            state_["heartbeat"] = today
    save_state(state_, now)


if __name__ == "__main__":
    once, dry = "--once" in sys.argv, "--dry" in sys.argv
    while True:
        scan(dry)
        if once:
            break
        time.sleep(SCAN_EVERY_SEC)
