"""
SMC-only bot: Gold + 9 forex pairs
----------------------------------
Smart Money Concepts ONLY: market structure (BOS / CHoCH), liquidity (BSL / SSL),
liquidity sweeps, order blocks, fair value gaps, premium / discount, and
multi-timeframe analysis. No RSI, MACD, moving averages or Bollinger Bands.

  H4  : overall direction (structure bias)
  H1  : structure, liquidity, premium/discount range
  M15 : liquidity sweep + structure confirmation + order block / FVG
  M5  : entry trigger once price has returned to the zone

A signal is sent ONLY when every condition lines up. Otherwise: NO TRADE.

pip install yfinance pandas numpy requests matplotlib
Env vars: TG_TOKEN, TG_CHAT_ID  (optional: TG_CHANNEL_ID, ACCOUNT_BALANCE,
          OANDA_API_KEY [uses OANDA prices when set, otherwise Yahoo], OANDA_ENV = practice|live)
Run: python forex_bot.py [--once] [--dry]

These rules are NOT backtested. Paper trade first. Not financial advice.
"""
import os, sys, io, time, json, logging
import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# name -> Yahoo tickers (tried in order), price decimals, pip size (None = quoted in dollars)
SYMBOLS = {
    "XAUUSD": {"tickers": ["XAUUSD=X", "GC=F"], "dp": 2, "pip": None},
    "EURUSD": {"tickers": ["EURUSD=X"], "dp": 5, "pip": 0.0001},
    "GBPUSD": {"tickers": ["GBPUSD=X"], "dp": 5, "pip": 0.0001},
    "USDJPY": {"tickers": ["USDJPY=X"], "dp": 3, "pip": 0.01},
    "AUDUSD": {"tickers": ["AUDUSD=X"], "dp": 5, "pip": 0.0001},
    "USDCAD": {"tickers": ["USDCAD=X"], "dp": 5, "pip": 0.0001},
    "USDCHF": {"tickers": ["USDCHF=X"], "dp": 5, "pip": 0.0001},
    "NZDUSD": {"tickers": ["NZDUSD=X"], "dp": 5, "pip": 0.0001},
    "EURJPY": {"tickers": ["EURJPY=X"], "dp": 3, "pip": 0.01},
    "GBPJPY": {"tickers": ["GBPJPY=X"], "dp": 3, "pip": 0.01},
}
POINT_VALUE = 100            # gold only: USD per $1 move for 1.00 lot (100 oz); brokers vary
RISK_PCT = 1.0               # max risk per trade, percent of account
ACCOUNT = float(os.getenv("ACCOUNT_BALANCE", "0") or 0)

PIV_N = {"4h": 2, "1h": 3, "15m": 3, "5m": 2}       # swing pivot strength (bars each side)
TAIL = {"4h": 400, "1h": 700, "15m": 1500, "5m": 1500}
DELTA = {"4h": pd.Timedelta("4h"), "1h": pd.Timedelta("1h"),
         "15m": pd.Timedelta("15min"), "5m": pd.Timedelta("5min")}
# ---- sensitivity: how strict the filters around the core SMC chain are ----
# The core chain is ALWAYS required: liquidity sweep -> structure break -> order block / FVG
# -> return to the zone -> M5 confirmation. Stops, 1:2 minimum R:R and the 1% risk rule never change.
MODE = os.getenv("SMC_MODE", "strict")          # "strict" | "balanced" | "relaxed"
PRESETS = {
    #            extra confluences | sweep look-back (M15 bars) | bars allowed for break | trigger max age (h)
    #            | premium/discount tolerance | max drift from zone, in R
    "strict":   dict(MIN_EXTRAS=2, SWEEP_LOOKBACK=64,  CONFIRM_BARS=32, MAX_TRIGGER_AGE_H=3.0, PD_LIMIT=0.50, CHASE_R=0.50),
    "balanced": dict(MIN_EXTRAS=1, SWEEP_LOOKBACK=96,  CONFIRM_BARS=48, MAX_TRIGGER_AGE_H=4.0, PD_LIMIT=0.55, CHASE_R=0.60),
    "relaxed":  dict(MIN_EXTRAS=0, SWEEP_LOOKBACK=128, CONFIRM_BARS=64, MAX_TRIGGER_AGE_H=6.0, PD_LIMIT=0.60, CHASE_R=0.75),
}
globals().update(PRESETS.get(MODE, PRESETS["strict"]))
CHANNEL_MIN_EXTRAS = 2       # the public channel only gets Medium/High setups; you get every one
HEARTBEAT_HOUR_UTC = 8       # daily status goes out on the first run at/after this hour
SCAN_EVERY_SEC = 300
STATE_FILE = "sent_state.json"

TOKEN, CHAT = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
OANDA_KEY = (os.getenv("OANDA_API_KEY") or "").strip()
OANDA_ENV = (os.getenv("OANDA_ENV") or "practice").strip().lower()   # a demo token only works on 'practice'
OANDA_GRAN = {"5m": "M5", "15m": "M15", "1h": "H1", "4h": "H4"}
ERRORS = {}                  # per-symbol data problems, shown in the daily report
NOTES = {}                   # per-symbol notices (e.g. "using the backup feed")
DERIV_ON = os.getenv("DERIV_FEED", "on").strip().lower() != "off"
DERIV_URLS = [                                                     # public price data, no account needed
    "wss://api.derivws.com/trading/v1/options/ws/public",        # Deriv's new public feed
    "wss://ws.binaryws.com/websockets/v3?app_id=1089",           # older address, still documented
    "wss://ws.derivws.com/websockets/v3?app_id=1089",            # original address (gave Cloudflare error 1016)
]
DERIV_URL = DERIV_URLS[0]
DERIV_WORKING, DERIV_DEAD, DERIV_PROBLEMS = {}, set(), []       # remembered during one run


class DerivUnreachable(Exception):
    pass
DERIV_GRAN = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400}
CHANNEL = os.getenv("TG_CHANNEL_ID", "-1005692328236")   # signals go here AND to you
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("bot")


# ======================= data =======================
def _clean(df):
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        want = {"open", "high", "low", "close"}
        for lvl in range(df.columns.nlevels):
            if want.issubset({str(v).lower() for v in df.columns.get_level_values(lvl)}):
                df.columns = df.columns.get_level_values(lvl)
                break
    df.columns = [str(c).lower() for c in df.columns]
    if not {"open", "high", "low", "close"}.issubset(df.columns):
        return None
    return df[["open", "high", "low", "close"]].dropna()


def fetch(ticker, interval, period):
    try:
        df = _clean(yf.download(ticker, period=period, interval=interval,
                                progress=False, auto_adjust=True))
    except Exception as e:
        log.warning("download failed %s %s: %s", ticker, interval, e)
        return None
    if df is None:
        return None
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    return df


def drop_flat_runs(df, min_run):
    """Remove stretches of zero-range candles. When a market is closed the feed can repeat the last
    price (open = high = low = close). That is not trading, and it would distort ATR and fool the
    'market closed' check. A single flat candle in a quiet market is kept; only runs are dropped."""
    flat = (df["high"].values == df["low"].values)
    if not flat.any():
        return df
    keep, i, n = np.ones(len(df), bool), 0, len(df)
    while i < n:
        if flat[i]:
            j = i
            while j < n and flat[j]:
                j += 1
            if j - i >= min_run:
                keep[i:j] = False
            i = j
        else:
            i += 1
    return df[keep]


FLAT_RUN = {"5m": 6, "15m": 2, "1h": 2, "4h": 2}      # how many flat candles in a row count as 'closed'


def closed_only(df, delta, now):
    return df[df.index + delta <= now]


def build_timeframes(d5, d15, d1h, now):
    """From raw M5 / M15 / H1 frames make the four closed-candle timeframes."""
    d1h = closed_only(d1h, DELTA["1h"], now)
    h4 = d1h.resample("4h").agg({"open": "first", "high": "max", "low": "min",
                                 "close": "last"}).dropna()
    out = {
        "5m": closed_only(d5, DELTA["5m"], now),
        "15m": closed_only(d15, DELTA["15m"], now),
        "1h": d1h,
        "4h": closed_only(h4, DELTA["4h"], now),
    }
    return {k: v.tail(TAIL[k]) for k, v in out.items()}


def fetch_oanda(sym, tf):
    """Completed mid-price candles from OANDA (never includes the still-forming candle)."""
    inst = f"{sym[:3]}_{sym[3:]}"                       # XAUUSD -> XAU_USD
    host = "api-fxtrade.oanda.com" if OANDA_ENV == "live" else "api-fxpractice.oanda.com"
    r = requests.get(f"https://{host}/v3/instruments/{inst}/candles",
                     params={"granularity": OANDA_GRAN[tf], "count": TAIL[tf], "price": "M"},
                     headers={"Authorization": f"Bearer {OANDA_KEY}",
                              "Accept-Datetime-Format": "RFC3339"}, timeout=25)
    if r.status_code != 200:
        msg = ""
        try:
            msg = str(r.json().get("errorMessage", ""))[:80]
        except Exception:
            pass
        hint = " (is the key from a demo account? set OANDA_ENV=live for a live one)" if r.status_code in (401, 403) else ""
        raise RuntimeError(f"OANDA error {r.status_code} on {inst} {OANDA_GRAN[tf]} {msg}{hint}")
    rows = [(c["time"], float(c["mid"]["o"]), float(c["mid"]["h"]),
             float(c["mid"]["l"]), float(c["mid"]["c"]))
            for c in r.json().get("candles", []) if c.get("complete")]
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
    df.index = pd.to_datetime(df.pop("time"), utc=True)
    return df


def _ask(ws, req):
    """Send one request and return the matching answer (or None)."""
    ws.send(json.dumps(req))
    for _ in range(20):
        msg = json.loads(ws.recv())
        if msg.get("req_id") == req["req_id"] or "candles" in msg or "error" in msg:
            return msg
    return None


def _fetch_deriv_at(sym, url):
    """Completed + forming candles from Deriv's free public feed (the forming one is dropped later)."""
    try:
        import websocket                          # pip install websocket-client
    except ImportError:
        raise RuntimeError("websocket-client is not installed")
    try:
        ws = websocket.create_connection(url, timeout=20)
    except Exception as e:
        raise DerivUnreachable(f"{url.split('/')[2]}: cannot connect ({str(e)[:60]})")
    out = {}
    try:
        for n, (tf, gran) in enumerate(DERIV_GRAN.items(), start=1):
            base = {"ticks_history": f"frx{sym}", "count": TAIL[tf], "end": "latest",
                    "style": "candles", "granularity": gran}
            resp = _ask(ws, {**base, "adjust_start_time": 1, "start": 1, "req_id": n * 2})
            if resp is not None and resp.get("error"):        # the newer feed can be stricter: retry the plain form
                resp = _ask(ws, {**base, "req_id": n * 2 + 1})
            if resp is None:
                raise RuntimeError(f"no answer for {tf}")
            if resp.get("error"):
                raise RuntimeError(str(resp["error"].get("message", "request rejected"))[:80])
            rows = resp.get("candles") or []
            if not rows:
                raise RuntimeError(f"no {tf} candles")
            df = pd.DataFrame(rows)
            df.index = pd.to_datetime(df["epoch"], unit="s", utc=True)
            out[tf] = drop_flat_runs(df[["open", "high", "low", "close"]].astype(float), FLAT_RUN[tf])
    finally:
        try:
            ws.close()
        except Exception:
            pass
    return out


def fetch_deriv(sym):
    """Try each known Deriv address; the first one that returns candles wins and is remembered."""
    urls = [DERIV_WORKING["url"]] if DERIV_WORKING.get("url") else []
    urls += [u for u in DERIV_URLS if u not in urls and u not in DERIV_DEAD]
    if not urls:
        raise RuntimeError("no Deriv address works: " + "; ".join(DERIV_PROBLEMS[-3:]))
    for u in urls:
        try:
            out = _fetch_deriv_at(sym, u)
            DERIV_WORKING["url"] = u
            return out
        except DerivUnreachable as e:
            DERIV_DEAD.add(u)
            DERIV_PROBLEMS.append(str(e))
        except Exception as e:
            DERIV_PROBLEMS.append(f"{u.split('/')[2]}: {str(e)[:70]}")
    raise RuntimeError("; ".join(DERIV_PROBLEMS[-3:]))


def _finish(d, now, src):
    d = {tf: closed_only(df, DELTA[tf], now).tail(TAIL[tf]) for tf, df in d.items()}
    if not (len(d["4h"]) >= 60 and len(d["1h"]) >= 200 and len(d["15m"]) >= 300 and len(d["5m"]) >= 300):
        raise RuntimeError("not enough history")
    d["src"] = src
    return d


def _yahoo(sym, now):
    for tk in SYMBOLS[sym]["tickers"]:
        d15 = fetch(tk, "15m", "30d")
        if d15 is None or len(d15) < 300:
            continue
        d5, d1h = fetch(tk, "5m", "10d"), fetch(tk, "1h", "730d")
        if d5 is None or d1h is None:
            continue
        tfs = build_timeframes(d5, d15, d1h, now)
        if (len(tfs["4h"]) >= 60 and len(tfs["1h"]) >= 200
                and len(tfs["15m"]) >= 300 and len(tfs["5m"]) >= 300):
            tfs["src"] = tk
            return tfs
    return None


def load_all(sym, now):
    """Price data, best source first: OANDA (if a key is set) -> Deriv -> Yahoo."""
    ERRORS.pop(sym, None)
    NOTES.pop(sym, None)
    problems = []
    if OANDA_KEY:
        try:
            d = {tf: fetch_oanda(sym, tf) for tf in OANDA_GRAN}
            if any(v is None for v in d.values()):
                raise RuntimeError("OANDA returned no candles")
            return _finish(d, now, "OANDA")
        except Exception as e:
            problems.append(str(e)[:120])
    if DERIV_ON:
        try:
            return _finish(fetch_deriv(sym), now, "Deriv")
        except Exception as e:
            problems.append(f"Deriv: {str(e)[:100]}")
    d = _yahoo(sym, now)
    if d is not None:
        if problems:
            NOTES[sym] = f"price data from the Yahoo backup ({problems[-1]})"
        return d
    ERRORS[sym] = "; ".join(problems + ["Yahoo returned no usable data"])
    return None


# ======================= SMC building blocks =======================
def atr(df, n=14):
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def mirror(df):
    """Flip prices so a SELL analysis can reuse the BUY logic."""
    return pd.DataFrame({"open": -df.open, "high": -df.low, "low": -df.high, "close": -df.close},
                        index=df.index)


def pivots(df, n):
    """Swing highs / lows: (bar index, price). A pivot is known only n bars later."""
    h, l = df.high.values, df.low.values
    hi, lo = [], []
    for i in range(n, len(df) - n):
        if h[i - n:i + n + 1].argmax() == n:
            hi.append((i, h[i]))
        if l[i - n:i + n + 1].argmin() == n:
            lo.append((i, l[i]))
    return hi, lo


def structure(df, n):
    """Market structure. A close beyond the latest swing = BOS (with trend) or CHoCH (against it)."""
    C = df.close.values
    hi, lo = pivots(df, n)
    hi_at = {i + n: (i, p) for i, p in hi}
    lo_at = {i + n: (i, p) for i, p in lo}
    last_sh = last_sl = None
    trend, events = 0, []
    for k in range(len(df)):
        if k in hi_at: last_sh = hi_at[k]
        if k in lo_at: last_sl = lo_at[k]
        if last_sh is not None and C[k] > last_sh[1]:
            events.append({"i": k, "dir": 1, "type": "BOS" if trend == 1 else "CHoCH",
                           "level": last_sh[1]})
            trend, last_sh = 1, None
        elif last_sl is not None and C[k] < last_sl[1]:
            events.append({"i": k, "dir": -1, "type": "BOS" if trend == -1 else "CHoCH",
                           "level": last_sl[1]})
            trend, last_sl = -1, None
    return {"events": events, "hi": hi, "lo": lo, "trend": trend}


def unswept_highs(df, pivs):
    """Swing highs (buy-side liquidity) that price has not traded through yet."""
    H = df.high.values
    return [(j, p) for j, p in pivs if len(H) > j + 1 and H[j + 1:].max() < p]


def pd_range(h1, s1):
    """H1 dealing range used for premium / discount."""
    if s1["hi"] and s1["lo"]:
        hi_p, lo_p = s1["hi"][-1][1], s1["lo"][-1][1]
        if hi_p > lo_p:
            return lo_p, hi_p
    w = h1.tail(100)
    return w.low.min(), w.high.max()


def find_sweeps(d, s15, s1):
    """Recent M15 bars that took sell-side liquidity (swing lows) and closed back above it."""
    m15, h1 = d["15m"], d["1h"]
    L, C, idx, N = m15.low.values, m15.close.values, m15.index, len(m15)
    n15, n1 = PIV_N["15m"], PIV_N["1h"]
    cands = []
    for j, p in s15["lo"]:
        cands.append((p, idx[j] + DELTA["15m"], idx[j] + (n15 + 1) * DELTA["15m"], "M15"))
    for j, p in s1["lo"]:
        t = h1.index[j]
        cands.append((p, t + DELTA["1h"], t + (n1 + 1) * DELTA["1h"], "H1"))
    out = []
    for k in range(N - 1, max(N - 1 - SWEEP_LOOKBACK, 0), -1):
        best = None
        for p, t_end, t_conf, src in cands:
            if idx[k] < t_conf:
                continue
            if not (L[k] < p and (C[k] > p or (k + 1 < N and C[k + 1] > p))):
                continue
            a = idx.searchsorted(t_end)
            if a < k and L[a:k].min() <= p:
                continue                      # that liquidity was already taken earlier
            key = (src == "H1", p)
            if best is None or key > best[0]:
                best = (key, p, src)
        if best:
            ext = L[k] if k + 1 >= N else min(L[k], L[k + 1])
            out.append({"k": k, "level": best[1], "src": best[2], "ext": ext})
            if len(out) >= 6:
                break
    return out


def find_ob(m15, Li, b, atr15):
    """Bullish order block: last down candle before the move that broke structure."""
    O, C, H, L = m15.open.values, m15.close.values, m15.high.values, m15.low.values
    order = list(range(Li, max(Li - 6, -1), -1)) + list(range(Li + 1, b))
    for t in order:
        if C[t] < O[t]:
            lo, hi = L[t], H[t]
            if hi - lo > 2 * atr15:           # keep the zone tight: use the candle body
                lo, hi = min(O[t], C[t]), max(O[t], C[t])
            return lo, hi
    return None


def find_fvg(m15, Li, b, atr15):
    """Largest still-valid bullish fair value gap created in the displacement leg."""
    H, L, C, N = m15.high.values, m15.low.values, m15.close.values, len(m15)
    best = None
    for i in range(Li + 2, min(b + 3, N)):
        lo, hi = H[i - 2], L[i]
        if hi - lo >= 0.1 * atr15:
            if i + 1 < N and C[i + 1:].min() < lo:
                continue                      # gap fully violated
            if best is None or hi - lo > best[1] - best[0]:
                best = (lo, hi)
    return best


# ======================= the SMC trade model =======================
def fail(stage, reason):
    return {"setup": None, "stage": stage, "reason": reason}


def analyze_bull(d, now, bias, dp=2):
    """BUY logic. For a SELL the caller passes mirrored prices (bias = -1)."""
    m15, m5, h1 = d["15m"], d["5m"], d["1h"]
    px = lambda x: x * bias                    # back to real prices for messages
    liq_taken = "sell-side" if bias == 1 else "buy-side"
    word = "bullish" if bias == 1 else "bearish"
    pdword = "discount" if bias == 1 else "premium"

    s15, s5, s1 = structure(m15, PIV_N["15m"]), structure(m5, PIV_N["5m"]), structure(h1, PIV_N["1h"])
    s4 = structure(d["4h"], PIV_N["4h"])
    sweeps = find_sweeps(d, s15, s1)
    if not sweeps:
        return fail(1, f"no {liq_taken} liquidity sweep in the last ~16 hours")

    O, H, L, C = m15.open.values, m15.high.values, m15.low.values, m15.close.values
    atr15, atr1h = atr(m15).iloc[-1], atr(h1).iloc[-1]
    best = None

    for sw in sweeps:
        k = sw["k"]
        ev = next((e for e in s15["events"] if e["dir"] == 1 and k <= e["i"] <= k + CONFIRM_BARS), None)
        if ev is None:
            r = fail(2, f"{liq_taken} liquidity swept at {px(sw['level']):.{dp}f} ({sw['src']}), "
                        f"but no M15 {word} CHoCH/BOS yet")
        else:
            r = chain(d, s15, s5, s1, s4, sw, ev, now, bias, atr15, atr1h, O, H, L, C, px, word, pdword, dp)
        if r["setup"]:
            return r
        if best is None or r["stage"] > best["stage"]:
            best = r
    return best


def chain(d, s15, s5, s1, s4, sw, ev, now, bias, atr15, atr1h, O, H, L, C, px, word, pdword, dp=2):
    m15, m5, h1 = d["15m"], d["5m"], d["1h"]
    k, b = sw["k"], ev["i"]
    lo_i = max(k - 3, 0)
    Li = lo_i + int(np.argmin(L[lo_i:b + 1]))
    ob, fvg = find_ob(m15, Li, b, atr15), find_fvg(m15, Li, b, atr15)
    if ob is None and fvg is None:
        return fail(3, "structure broke, but no valid order block or fair value gap formed")

    overlap = None
    if ob and fvg:
        lo_o, hi_o = max(ob[0], fvg[0]), min(ob[1], fvg[1])
        if hi_o > lo_o:
            overlap = (lo_o, hi_o)
    if overlap:
        (zlo, zhi), poi = overlap, f"{word.capitalize()} order block + FVG overlap"
    elif ob:
        (zlo, zhi), poi = ob, f"{word.capitalize()} order block"
    else:
        (zlo, zhi), poi = fvg, f"{word.capitalize()} fair value gap"

    sl = min(L[Li], sw["ext"], zlo) - 0.25 * atr15
    entry = (zlo + zhi) / 2
    R = entry - sl
    zone_txt = f"{px(zlo if bias == 1 else zhi):.{dp}f}-{px(zhi if bias == 1 else zlo):.{dp}f}"

    rng_lo, rng_hi = pd_range(h1, s1)
    pos = (entry - rng_lo) / (rng_hi - rng_lo) if rng_hi > rng_lo else 0.5
    if pos > PD_LIMIT:
        return fail(4, f"zone {zone_txt} sits in {'premium' if bias == 1 else 'discount'} "
                       f"- not a favourable area to {'buy' if bias == 1 else 'sell'}")

    t_b = m15.index[b] + DELTA["15m"]
    i5 = m5.index.searchsorted(t_b)
    if i5 >= len(m5):
        return fail(5, "waiting for new M5 candles")
    C5, L5 = m5.close.values, m5.low.values
    if C5[i5:].min() <= sl:
        return fail(3, "setup invalidated: price closed beyond the stop level")
    touch = np.where(L5[i5:] <= zhi)[0]
    if len(touch) == 0:
        return fail(5, f"valid zone {zone_txt}, waiting for price to return to it")
    t0 = i5 + int(touch[0])
    viol = np.where(C5[t0:] < zlo)[0]
    first_viol = t0 + int(viol[0]) if len(viol) else None
    trig = next((e for e in s5["events"] if e["dir"] == 1 and e["i"] >= t0), None)
    if first_viol is not None and (trig is None or trig["i"] >= first_viol):
        return fail(6, f"price closed through zone {zone_txt} before an M5 confirmation: zone invalidated")
    if trig is None:
        return fail(6, f"price is in zone {zone_txt}, waiting for an M5 {word} CHoCH/BOS")
    trig_time = m5.index[trig["i"]] + DELTA["5m"]
    age_h = (now - trig_time).total_seconds() / 3600
    if age_h > MAX_TRIGGER_AGE_H:
        return fail(6, f"M5 trigger was {age_h:.1f}h ago - missed, not chasing")

    # risk and targets
    if R < 0.25 * atr15:
        return fail(7, "stop would be too tight to be meaningful")
    if R > 3 * atr1h:
        return fail(7, "stop would be too wide for a clean 1% risk")
    price_now = C5[-1]
    if price_now - entry > CHASE_R * R:
        return fail(7, "price has already moved away from the zone - not chasing")

    levels = {}
    for df_, s_, name in ((m15, s15, "M15"), (h1, s1, "H1"), (d["4h"], s4, "H4")):
        for _, p in unswept_highs(df_, s_["hi"]):
            if p > entry:
                levels.setdefault(float(p), name)
    ladder = sorted(levels.items())
    r_of = lambda p: (p - entry) / R
    lv2 = next(((p, n) for p, n in ladder if r_of(p) >= 2.0), None)
    if lv2 is None:
        return fail(7, "nearest liquidity targets give less than 1:2 risk-to-reward")
    lv1 = next(((p, n) for p, n in ladder if r_of(p) >= 1.0), None)
    tp2, tp2_src = lv2
    if lv1 is None or lv1[0] >= tp2:
        tp1, tp1_src = entry + R, "1R partial"
    else:
        tp1, tp1_src = lv1
    lv3 = next(((p, n) for p, n in ladder if p > tp2 + 0.25 * R), None)
    tp3, tp3_src = lv3 if lv3 else (tp2 + R, "extension")

    extras = []
    if s1["trend"] == 1: extras.append("H1 structure agrees")
    if sw["src"] == "H1": extras.append("swept an H1 liquidity pool")
    if overlap: extras.append("OB + FVG overlap")
    if pos <= 0.35: extras.append(f"deep {pdword}")
    if ev["type"] == "CHoCH": extras.append("M15 change of character")
    if len(extras) < MIN_EXTRAS:
        return fail(7, f"setup exists but confluence is too low ({len(extras)}/5)")
    conf = "High" if len(extras) >= 4 else ("Medium" if len(extras) >= 2 else "Low")

    setup = {
        "dir": bias, "entry": entry, "sl": sl, "zone": (zlo, zhi), "poi": poi,
        "tp": [(tp1, tp1_src), (tp2, tp2_src), (tp3, tp3_src)],
        "rr": [r_of(tp1), r_of(tp2), r_of(tp3)], "R": R,
        "sweep_level": sw["level"], "sweep_src": sw["src"],
        "sweep_time": m15.index[sw["k"]], "sweep_k": sw["k"],
        "m15_event": ev["type"], "m5_event": trig["type"], "trig_time": trig_time,
        "pd_pos": pos if bias == 1 else 1 - pos, "extras": extras, "confidence": conf, "n_extras": len(extras),
        "age_h": age_h,
        "key": f"{'BUY' if bias == 1 else 'SELL'}|{m15.index[sw['k']].isoformat()}",
    }
    return {"setup": setup, "stage": 8, "reason": "valid setup"}


def to_real(setup, bias):
    """Convert a mirrored (SELL) setup back to real prices."""
    if bias == 1:
        return setup
    s = dict(setup)
    s["entry"], s["sl"] = -s["entry"], -s["sl"]
    s["zone"] = (-s["zone"][1], -s["zone"][0])
    s["tp"] = [(-p, n) for p, n in s["tp"]]
    s["sweep_level"] = -s["sweep_level"]
    return s


def analyze(d, now, dp=2):
    """Full multi-timeframe read. Returns a status dict; 'setup' is set only for a valid trade."""
    s4, s1 = structure(d["4h"], PIV_N["4h"]), structure(d["1h"], PIV_N["1h"])
    bias = s4["trend"]
    lo, hi = pd_range(d["1h"], s1)
    price = d["5m"].close.iloc[-1]
    pos = (price - lo) / (hi - lo) if hi > lo else None
    info = {"bias": bias, "h1": s1["trend"], "pos": pos}
    last_end = d["5m"].index[-1] + DELTA["5m"]
    if (now - last_end) > pd.Timedelta(hours=3):
        return {**info, "stage": 0, "setup": None, "reason": "market closed or price feed is stale"}
    if bias == 0:
        return {**info, "stage": 0, "setup": None, "reason": "H4 direction is unclear"}
    dd = d if bias == 1 else {k: mirror(v) for k, v in d.items() if k != "src"}
    res = analyze_bull(dd, now, bias, dp)
    if res["setup"]:
        res = {**res, "setup": to_real(res["setup"], bias)}
    return {**info, **res}


# ======================= alerts =======================
def build_alert(s, src, sym):
    cfg = SYMBOLS[sym]
    dp = cfg["dp"]
    f = lambda x: f"{x:,.{dp}f}"
    buy = s["dir"] == 1
    zlo, zhi = s["zone"]
    liq = "Sell-side" if buy else "Buy-side"
    word = "bullish" if buy else "bearish"
    pdw = ("discount" if buy else "premium")
    pp = s["pd_pos"]
    if pp < 0:
        ptxt = "below the H1 range (deep discount)"
    elif pp > 1:
        ptxt = "above the H1 range (deep premium)"
    else:
        ptxt = f"{pp:.0%} of H1 range ({pdw})"
    risk_dist = abs(s["entry"] - s["sl"])
    dist_txt = f"${risk_dist:.2f}" if cfg["pip"] is None else f"{risk_dist / cfg['pip']:.1f} pips"
    lines = [
        f"<b>{'🟢 BUY' if buy else '🔴 SELL'} {sym}</b>  |  SMC setup  |  Confidence: <b>{s['confidence']}</b>",
        f"H4 bias: {word.capitalize()}",
        f"Liquidity: {liq} swept at {f(s['sweep_level'])} ({s['sweep_src']})",
        f"POI: {s['poi']}",
        f"Entry zone: {f(zlo)} - {f(zhi)}  (mid {f(s['entry'])})",
        f"SL: {f(s['sl'])}  (risk distance {dist_txt})",
        f"TP1: {f(s['tp'][0][0])}  (1:{s['rr'][0]:.1f}, {s['tp'][0][1]})",
        f"TP2: {f(s['tp'][1][0])}  (1:{s['rr'][1]:.1f}, {s['tp'][1][1]})",
        f"TP3: {f(s['tp'][2][0])}  (1:{s['rr'][2]:.1f}, {s['tp'][2][1]})",
        "",
        f"<i>Why: {liq.lower()} liquidity was taken, M15 printed a {word} {s['m15_event']}, "
        f"price returned to the zone ({ptxt}) and M5 confirmed with a {word} {s['m5_event']}. "
        f"Extras: {', '.join(s['extras'])}.</i>",
        "Risk max 1% per trade. Never widen the stop.",
    ]
    if s.get("price_now") is not None:
        i = next((j for j, l in enumerate(lines) if l.startswith("Entry zone")), 3)
        lines.insert(i + 1, f"Price now: {f(s['price_now'])}  (data: {src})")
    if s.get("n_extras", 0) < 2:
        lines.insert(1, "⚠️ Low confidence: core SMC chain is complete but few extra confluences. Consider a smaller size or skipping.")
    if sym == "XAUUSD" and ACCOUNT > 0:
        lots = (ACCOUNT * RISK_PCT / 100) / (s["R"] * POINT_VALUE)
        lines.append(f"Size for 1% of {ACCOUNT:,.0f}: about {lots:.2f} lots (check your broker's contract size).")
    if sym == "XAUUSD" and src == "GC=F":
        lines.append("<i>Prices from GC=F futures: may differ from your broker's spot gold by a few dollars.</i>")
    if src == "OANDA":
        lines.append("<i>Price feed: OANDA (mid prices; real fills use bid/ask).</i>")
    return "\n".join(lines)


def make_chart(m15, s, sym, n=110):
    d = m15.iloc[-n:]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    bg = "#0e1117"
    fig.patch.set_facecolor(bg); ax.set_facecolor(bg)
    up = (d.close >= d.open).values
    cols = ["#26a69a" if u else "#ef5350" for u in up]
    ax.vlines(x, d.low.values, d.high.values, colors=cols, linewidth=1)
    ax.bar(x, (d.close - d.open).abs().clip(lower=1e-9).values,
           bottom=np.minimum(d.open.values, d.close.values), color=cols, width=0.7)
    zlo, zhi = s["zone"]
    ax.axhspan(zlo, zhi, color="#4fc3f7", alpha=0.22)
    dp = SYMBOLS[sym]["dp"]
    marks = [(s["tp"][2][0], "TP3", "#26a69a"), (s["tp"][1][0], "TP2", "#26a69a"),
             (s["tp"][0][0], "TP1", "#26a69a"), (s["entry"], "Entry", "#4fc3f7"),
             (s["sl"], "SL", "#ef5350")]
    for val, name, c in marks:
        ax.hlines(val, -1, len(d) + 0.5, colors=c, linestyles="--", linewidth=1, alpha=0.9)
        ax.text(len(d) + 1.5, val, f"{name} {val:.{dp}f}", color=c, va="center", fontsize=8)
    ks = m15.index.get_loc(s["sweep_time"]) - (len(m15) - len(d))
    if 0 <= ks < len(d):
        ax.scatter([ks], [s["sweep_level"]], color="#ffd54f", zorder=5, s=28)
        ax.text(ks, s["sweep_level"], " sweep", color="#ffd54f", fontsize=7, va="top" if s["dir"] == 1 else "bottom")
    lo = min(d.low.min(), s["sl"]); hi = max(d.high.max(), s["tp"][2][0])
    pad = (hi - lo) * 0.05
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlim(-1, len(d) + 16)
    ticks = list(range(0, len(d), 20))
    ax.set_xticks(ticks)
    ax.set_xticklabels([d.index[i].strftime("%d %b %H:%M") for i in ticks], color="#cccccc", fontsize=7)
    ax.tick_params(colors="#cccccc", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#333333")
    ax.set_title(f"{sym} M15 - {'BUY' if s['dir'] == 1 else 'SELL'} (SMC)", color="white", fontsize=11)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg)
    plt.close(fig)
    buf.seek(0)
    return buf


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


def send_photo(buf, caption, dry=False, chat=None):
    chat = chat or CHAT
    if dry or not (TOKEN and chat):
        open("chart_smc.png", "wb").write(buf.getvalue())
        print(strip(caption), "\n[chart saved: chart_smc.png]\n"); return
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendPhoto",
                      data={"chat_id": chat, "caption": caption, "parse_mode": "HTML"},
                      files={"photo": ("chart.png", buf, "image/png")}, timeout=30)
    if not r.ok:
        log.warning("Telegram photo error (%s): %s", chat, r.text)
        send_text(caption, dry, chat)


def send_setup(sym, m15, setup, src, dry=False):
    text = build_alert(setup, src, sym)
    to_channel = setup.get("n_extras", 0) >= CHANNEL_MIN_EXTRAS
    targets = [t for t in dict.fromkeys([CHANNEL if to_channel else None, CHAT]) if t] or [None]
    try:
        data = make_chart(m15, setup, sym).getvalue()
    except Exception as e:
        log.exception("chart failed: %s", e)
        data = None
    for t in targets:
        if data and len(text) <= 1000:
            send_photo(io.BytesIO(data), text, dry, t)
        else:
            if data:
                send_photo(io.BytesIO(data), f"<b>{'BUY' if setup['dir'] == 1 else 'SELL'} {sym}</b> chart", dry, t)
            send_text(text, dry, t)


# ======================= memory + scan =======================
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


def status_line(sym, res, src):
    name = {1: "Bullish", -1: "Bearish", 0: "Unclear"}
    pos = res.get("pos")
    ptxt = "n/a" if pos is None else f"{pos:.0%}"
    head = f"<b>{sym}</b>: H4 {name[res['bias']]} | H1 {name[res['h1']]} | {ptxt} of H1 range"
    if res.get("setup"):
        return f"{head}\n   ✅ Valid setup found and sent."
    return f"{head}\n   ⛔ NO TRADE: {res['reason']}"


def scan(dry=False):
    now = pd.Timestamp.now(tz="UTC")
    st = load_state()
    sent_now, lines, srcs = 0, [], set()
    price_check, h4_opens = [], ""
    for sym, cfg in SYMBOLS.items():
        try:
            data = load_all(sym, now)
        except Exception as e:
            log.exception("%s data load failed: %s", sym, e)
            data = None
        if data is None:
            lines.append(f"<b>{sym}</b>: ⚠️ no usable price data - {ERRORS.get(sym, 'unknown reason')}")
            continue
        srcs.add(data["src"] if data["src"] in ("OANDA", "Deriv") else "Yahoo")
        c5, t5 = data["5m"].iloc[-1], data["5m"].index[-1]
        price_check.append(f"{sym}  {t5:%H:%M}  O {c5.open:.{cfg['dp']}f}  H {c5.high:.{cfg['dp']}f}  "
                           f"L {c5.low:.{cfg['dp']}f}  C {c5.close:.{cfg['dp']}f}")
        if not h4_opens:
            h4_opens = ", ".join(f"{t:%H:%M}" for t in data["4h"].index[-4:])
        try:
            res = analyze(data, now, cfg["dp"])
            line = status_line(sym, res, data["src"])
            if NOTES.get(sym):
                line += f"\n   ℹ️ {NOTES[sym]}"
            s = res.get("setup")
            if s:
                s["price_now"] = float(data["5m"].close.iloc[-1])
                s["key"] = f"{sym}|{s['key']}"
                if s["key"] not in st["sent"]:
                    send_setup(sym, data["15m"], s, data["src"], dry)
                    st["sent"][s["key"]] = now.isoformat()
                    sent_now += 1
                else:
                    line += " (already sent earlier)"
            lines.append(line)
        except Exception as e:
            log.exception("%s analysis failed: %s", sym, e)
            lines.append(f"<b>{sym}</b>: ⚠️ analysis error ({type(e).__name__})")
        time.sleep(0.3)           # be gentle with Yahoo

    # a report on every manual tap of "Run workflow", but NOT on the automatic 15-minute
    # starts from cron-job.org (those pass source=cron)
    manual = (os.getenv("GITHUB_EVENT_NAME") == "workflow_dispatch"
              and os.getenv("TRIGGER_SOURCE", "manual") != "cron")
    today = now.strftime("%Y-%m-%d")
    due = now.hour >= HEARTBEAT_HOUR_UTC and st.get("heartbeat") != today
    if dry or manual or due:
        report = "\n".join(lines)
        head = (f"<b>✅ SMC bot is running</b>\n{now.strftime('%d %b %H:%M UTC')}\n"
                f"{len(SYMBOLS)} markets | {sent_now} new signal(s) sent\n"
                f"Price data: {', '.join(sorted(srcs)) or 'none'}\n\n")
        msg = head + report
        if len(msg) <= 3900:
            send_text(msg, dry, CHAT)
        else:                                    # Telegram limit is 4096 characters
            send_text(head + "\n".join(lines[:len(lines) // 2]), dry, CHAT)
            send_text("\n".join(lines[len(lines) // 2:]), dry, CHAT)
        if now.hour >= HEARTBEAT_HOUR_UTC:
            st["heartbeat"] = today
    if (manual or dry) and price_check:
        send_text("<b>📏 Price check</b>  (last CLOSED 5-minute candle, times in UTC)\n"
                  + "\n".join(price_check)
                  + f"\n\n4-hour candles open at (UTC): {h4_opens}\n"
                  + "Compare with the same candle on your FBS or Headway chart. "
                  + "Your chart time = UTC + your broker's server offset.", dry, CHAT)
    save_state(st, now)


if __name__ == "__main__":
    once, dry = "--once" in sys.argv, "--dry" in sys.argv
    while True:
        scan(dry)
        if once:
            break
        time.sleep(SCAN_EVERY_SEC)
