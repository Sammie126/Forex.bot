"""
Backtest of the SMC bot's EXACT logic
-------------------------------------
This file does not re-implement the strategy. It imports forex_bot.py and calls the same
analyze() function the live bot calls, at every time step, feeding it only candles that
had already CLOSED at that moment (no look-ahead). Every signal is then traded on the
following M5 candles with spread, slippage and (optional) commission.

  python backtest.py replay --symbol EURUSD --years 3 --step 60   -> bt_trades_EURUSD.csv
  python backtest.py report                                        -> verdict (+ Telegram)

Trade rules that must be assumed (the bot only sends alerts, it does not manage trades):
  fill   : "market" = you act on the alert and buy/sell at the next M5 open (+spread +slippage)
           "limit"  = you place a limit at the middle of the entry zone and wait up to 24h
  manage : "V1" = whole position closes at TP2 or at the stop
           "V2" = 1/3 at TP1, 1/3 at TP2, 1/3 at TP3, stop moves to breakeven after TP1
  a bar that touches both stop and target counts as a STOP (worst case).
  one trade at a time per market.

COSTS BELOW ARE ASSUMPTIONS. Replace them with your broker's real average spreads.
"""
import os, sys, json, glob, argparse, time, lzma
import concurrent.futures as cf
import requests
import numpy as np
import pandas as pd

import forex_bot as fb

# typical retail spread, in PRICE units (EURUSD 0.00012 = 1.2 pips; gold 0.40 = 40 cents)
SPREAD = {"XAUUSD": 0.40, "EURUSD": 0.00012, "GBPUSD": 0.00015, "USDJPY": 0.015, "AUDUSD": 0.00015,
          "USDCAD": 0.00020, "USDCHF": 0.00020, "NZDUSD": 0.00020, "EURJPY": 0.025, "GBPJPY": 0.035}
# slippage against you on market entries and stop exits (about 0.3 pip; gold 10 cents)
SLIP = {"XAUUSD": 0.10, "EURUSD": 0.00003, "GBPUSD": 0.00003, "USDJPY": 0.003, "AUDUSD": 0.00003,
        "USDCAD": 0.00003, "USDCHF": 0.00003, "NZDUSD": 0.00003, "EURJPY": 0.003, "GBPJPY": 0.003}
COMMISSION = {s: 0.0 for s in SPREAD}      # round-trip commission in PRICE units (0 = spread-only account)
COST_SCENARIOS = {"gross": 0.0, "base": 1.0, "stress": 2.0}      # multiples of the costs above
VARIANTS, FILLS = ("V1", "V2"), ("market", "limit")
MAX_HOLD_BARS = 288 * 5                    # close at market after 5 days
LIMIT_WAIT_BARS = 288                      # a limit order is cancelled after 24h
DAY = pd.Timedelta(days=1)


# ======================= data =======================
# Deriv's free public price feed. The ORIGINAL address (ws.derivws.com) is dead (Cloudflare error 1016).
DERIV_URLS = ["wss://api.derivws.com/trading/v1/options/ws/public",       # Deriv's new public feed (no account)
              "wss://ws.binaryws.com/websockets/v3?app_id=1089"]          # older documented address


def _connect():
    import websocket
    problems = []
    for u in DERIV_URLS:
        try:
            return websocket.create_connection(u, timeout=30), u
        except Exception as e:
            problems.append(f"{u.split('/')[2]}: {str(e)[:90]}")
    raise RuntimeError("cannot connect to any Deriv address -> " + " | ".join(problems))


def _request(var, sym, end, n):
    """Three request styles, from the old API's habits to the strictest new-API form."""
    base = {"ticks_history": f"frx{sym}", "end": end, "style": "candles", "granularity": 300, "req_id": n}
    if var == 0:
        return {**base, "count": 5000, "adjust_start_time": 1, "start": 1}
    if var == 1:
        return {**base, "count": 5000}
    return {**base, "count": 1000, "subscribe": 0}


def download_m5(sym, years):
    """Page backwards through Deriv's free M5 candle history."""
    target = int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=365 * years)).timestamp())
    ws, url = _connect()
    print(f"{sym}: connected to {url.split('/')[2]}", flush=True)
    end, chunks, n, var, last_err = "latest", [], 0, 0, None
    try:
        while True:
            n += 1
            resp = None
            for _ in range(20):
                ws.send(json.dumps(_request(var, sym, end, n)))
                for _ in range(20):
                    msg = json.loads(ws.recv())
                    if msg.get("req_id") == n or "candles" in msg or "error" in msg:
                        resp = msg
                        break
                if resp is not None and resp.get("error") and var < 2:
                    last_err, var, resp = resp["error"], var + 1, None      # retry the same page, simpler request
                    n += 1
                    continue
                break
            if resp is None or resp.get("error"):
                last_err = (resp or {}).get("error", last_err)
                print("download stopped:", last_err, flush=True)
                break
            rows = resp.get("candles") or []
            if not rows:
                break
            chunks.append(pd.DataFrame(rows))
            first = int(rows[0]["epoch"])
            if first <= target or (end != "latest" and first >= end):
                break
            end = first - 1
            time.sleep(0.15)
    finally:
        ws.close()
    if not chunks:
        raise RuntimeError(f"no candles downloaded from {url.split('/')[2]}: {last_err}")
    df = pd.concat(chunks).drop_duplicates("epoch").sort_values("epoch")
    df.index = pd.to_datetime(df["epoch"], unit="s", utc=True)
    df = df[["open", "high", "low", "close"]].astype(float)
    before = len(df)
    df = fb.drop_flat_runs(df, fb.FLAT_RUN["5m"])          # weekends / closures the feed pads with flat candles
    print(f"{sym}: removed {before - len(df)} flat (market-closed) candles of {before}", flush=True)
    return df[df.index + fb.DELTA["5m"] <= pd.Timestamp.now(tz="UTC")]


# ======================= long history: Dukascopy (free, no account) =======================
# 1-minute candle files, one per day. Because I cannot see the real files from here, the reader
# does NOT assume the column order or the price scale: it works both out from the data itself and
# then cross-checks the result against Deriv's recent candles.
DUKA_URL = "https://datafeed.dukascopy.com/datafeed"
PRICE_RANGE = {"XAUUSD": (1200, 5500), "EURUSD": (0.85, 1.45), "GBPUSD": (1.0, 1.7), "USDJPY": (90, 180),
               "AUDUSD": (0.5, 0.95), "USDCAD": (1.1, 1.6), "USDCHF": (0.75, 1.1), "NZDUSD": (0.5, 0.9),
               "EURJPY": (110, 195), "GBPJPY": (125, 230)}
_REC = np.dtype([("t", ">i4"), ("a", ">i4"), ("b", ">i4"), ("c", ">i4"), ("d", ">i4"), ("v", ">f4")])


DUKA_WHY = {}                                  # reason -> count, shown if the download fails
DUKA_HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
                "Accept": "*/*"}


def _why(reason):
    DUKA_WHY[reason] = DUKA_WHY.get(reason, 0) + 1


def _duka_get(sym, day):
    """One day of M1 candles as raw bytes. b'' = no trading that day. None = failed after retries."""
    url = f"{DUKA_URL}/{sym}/{day:%Y}/{day.month - 1:02d}/{day:%d}/BID_candles_min_1.bi5"
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=25, headers=DUKA_HEADERS)
            if r.status_code == 404:
                time.sleep(0.1)
                return day, b""
            if r.status_code == 200:
                try:
                    raw = lzma.decompress(r.content) if r.content else b""
                    time.sleep(0.15)                       # be polite: the server rate-limits (HTTP 503)
                    return day, raw
                except Exception as e:
                    _why(f"file would not decompress ({type(e).__name__})")
            else:
                _why(f"HTTP {r.status_code}")
        except Exception as e:
            _why(f"{type(e).__name__}: {str(e)[:70]}")
        time.sleep(2 * 2 ** attempt)                       # 2, 4, 8, 16, 32 seconds
    return day, None


def _duka_fetch_all(sym, days, workers=3, passes=4, max_minutes=35):
    """Download every day. Slow and steady, then go back for the days that failed (with fewer workers)."""
    got, todo, t0 = {}, list(days), time.time()
    for p_ in range(passes):
        if not todo:
            break
        with cf.ThreadPoolExecutor(workers if p_ == 0 else 2) as ex:
            for d, raw in ex.map(lambda d: _duka_get(sym, d), todo):
                if raw is not None:
                    got[d] = raw
        todo = [d for d in days if d not in got]
        print(f"{sym}: pass {p_ + 1}: {len(got)} of {len(days)} days downloaded, {len(todo)} still missing", flush=True)
        if todo and (time.time() - t0) / 60 > max_minutes:
            print(f"{sym}: time limit reached, stopping retries", flush=True)
            break
        if todo:
            time.sleep(30)                                 # let the server cool down
    return got, todo


def _assign_ohlc(X, ts):
    """X = 4 integer columns. Work out which is high, low, open, close from the data itself."""
    is_max = (X == X.max(axis=0)).mean(axis=1)
    is_min = (X == X.min(axis=0)).mean(axis=1)
    hi, lo = int(is_max.argmax()), int(is_min.argmax())
    if hi == lo or is_max[hi] < 0.99 or is_min[lo] < 0.99:
        raise RuntimeError("cannot tell which column is high/low (file layout not as expected)")
    rest = [i for i in range(4) if i not in (hi, lo)]
    cont = np.diff(ts) == 60                                   # consecutive minutes: open[t] should equal close[t-1]
    def gap(o, c):
        return float(np.abs(X[o][1:][cont] - X[c][:-1][cont]).mean())
    o, c = (rest[0], rest[1]) if gap(rest[0], rest[1]) <= gap(rest[1], rest[0]) else (rest[1], rest[0])
    return o, hi, lo, c


def _infer_scale(sym, close_int):
    lo, hi = PRICE_RANGE[sym]
    med = float(np.median(close_int))
    for sc in (10, 100, 1_000, 10_000, 100_000, 1_000_000):
        if lo <= med / sc <= hi:
            return sc
    raise RuntimeError(f"cannot work out the price scale (median raw value {med:.0f})")


def download_dukascopy(sym, years, workers=3):
    days = [pd.Timestamp.now(tz="UTC").tz_localize(None).normalize() - (i + 1) * DAY for i in range(int(365 * years))]
    days = sorted(d for d in days if d.weekday() != 5)         # no trading on Saturdays
    time.sleep(8 * list(PRICE_RANGE).index(sym))               # stagger the 10 markets so they do not hit the server together
    got, missing = _duka_fetch_all(sym, days, workers)
    failed = len(missing)
    have = [(d, got[d]) for d in sorted(got) if got[d]]
    print(f"{sym}: Dukascopy {len(have)} trading days downloaded, {len(got) - len(have)} without data, {failed} failed", flush=True)
    if failed > 0.03 * len(days) or len(have) < 0.5 * len(days) * 5 / 6:
        top = ", ".join(f"{k} x{v}" for k, v in sorted(DUKA_WHY.items(), key=lambda kv: -kv[1])[:3]) or "no detail"
        raise RuntimeError(f"Dukascopy download incomplete ({failed} failed, {len(have)} usable of {len(days)} days). Reasons: {top}")
    if failed:
        print(f"{sym}: WARNING {failed} days are missing (small gaps in the history)", flush=True)
    ts, cols = [], [[], [], [], []]
    for d, raw in have:
        if len(raw) % 24:
            continue
        rec = np.frombuffer(raw, dtype=_REC)
        ts.append(int(d.tz_localize("UTC").timestamp()) + rec["t"].astype(np.int64))
        for i, k in enumerate("abcd"):
            cols[i].append(rec[k].astype(np.int64))
    ts, X = np.concatenate(ts), np.vstack([np.concatenate(c) for c in cols])
    o, h, l, c = _assign_ohlc(X, ts)
    scale = _infer_scale(sym, X[c])
    m1 = pd.DataFrame({"open": X[o] / scale, "high": X[h] / scale, "low": X[l] / scale, "close": X[c] / scale},
                      index=pd.to_datetime(ts, unit="s", utc=True)).sort_index()
    m1 = m1[~m1.index.duplicated()]
    m1 = m1[(m1.low > 0) & (m1.high >= m1.low)]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    m5 = m1.resample("5min").agg(agg).dropna()
    before = len(m5)
    m5 = fb.drop_flat_runs(m5, fb.FLAT_RUN["5m"])
    m5 = m5[m5.index + fb.DELTA["5m"] <= pd.Timestamp.now(tz="UTC")]
    info = {"source": "dukascopy", "scale": scale, "layout": "open,high,low,close = cols %d,%d,%d,%d" % (o, h, l, c),
            "flat_removed": before - len(m5), "missing_days": failed, "shift_hours": 0, "overlap_diff": None, "overlap_bars": 0}
    # cross-check against Deriv's recent candles: catches a wrong price scale or a time offset
    try:
        ref = download_m5(sym, 0.08)
        best = None
        for hrs in range(-4, 5):
            sh = m5.close.copy()
            sh.index = sh.index + pd.Timedelta(hours=hrs)
            j = ref.close.to_frame("r").join(sh.to_frame("d"), how="inner")
            if len(j) >= 500:
                diff = float((j.r - j.d).abs().median() / j.r.median())
                if best is None or diff < best[1]:
                    best = (hrs, diff, len(j))
                if hrs == 0:
                    zero = (diff, len(j))
        if best:
            if best[0] != 0 and best[1] < 0.5 * zero[0]:
                m5.index = m5.index + pd.Timedelta(hours=best[0])
                info["shift_hours"] = best[0]
                print(f"{sym}: Dukascopy times were off by {best[0]}h, corrected", flush=True)
            use = best if info["shift_hours"] else (0, zero[0], zero[1])
            info["overlap_diff"], info["overlap_bars"] = use[1], use[2]
            print(f"{sym}: Dukascopy vs Deriv over {use[2]} candles: median difference {use[1]:.4%} of price", flush=True)
            if use[1] > 0.005:
                raise RuntimeError(f"Dukascopy prices disagree with Deriv by {use[1]:.2%} - not trusting this data")
        else:
            print(f"{sym}: not enough overlap with Deriv to cross-check", flush=True)
    except RuntimeError as e:
        if "not trusting" in str(e):
            raise
        print(f"{sym}: could not cross-check against Deriv ({str(e)[:80]})", flush=True)
    return m5, info


def get_history(sym, years, source="auto"):
    """Long history from Dukascopy; Deriv (short history) only as a fallback."""
    if source in ("auto", "dukascopy"):
        try:
            return download_dukascopy(sym, years)
        except Exception as e:
            print(f"{sym}: Dukascopy failed ({type(e).__name__}: {str(e)[:160]})", flush=True)
            if source == "dukascopy":
                raise
            print(f"{sym}: falling back to Deriv - history will be SHORT", flush=True)
    return download_m5(sym, years), {"source": "deriv"}


class Frames:
    """All four timeframes built once from M5; .at(t) returns only candles closed by time t."""
    def __init__(self, m5):
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        self.tf = {"5m": m5,
                   "15m": m5.resample("15min").agg(agg).dropna(),
                   "1h": m5.resample("1h").agg(agg).dropna(),
                   "4h": m5.resample("4h").agg(agg).dropna()}
        # always compare in NANOSECONDS: newer pandas may store the index in s/ms/us, which would
        # silently let future candles through
        self.end = {k: (v.index + fb.DELTA[k]).values.astype("datetime64[ns]").astype("int64")
                    for k, v in self.tf.items()}

    def at(self, t):
        out = {}
        for k, df in self.tf.items():
            n = int(np.searchsorted(self.end[k], t.value, side="right"))
            out[k] = df.iloc[max(0, n - fb.TAIL[k]):n]
        return out


# ======================= replay: collect the signals the live bot would have sent =======================
def collect_signals(sym, m5, start, end, step_min, log_every=2000):
    fr, dp = Frames(m5), fb.SYMBOLS[sym]["dp"]
    sigs, seen = [], set()
    ts = pd.date_range(start, end, freq=f"{step_min}min", tz="UTC")
    stale_ns = int(3 * 3600 * 1e9)
    for i, t in enumerate(ts):
        n5 = int(np.searchsorted(fr.end["5m"], t.value, side="right"))
        if n5 < 300 or t.value - fr.end["5m"][n5 - 1] > stale_ns:
            continue                                    # market closed / no data
        d = fr.at(t)
        if len(d["4h"]) < 60 or len(d["1h"]) < 200 or len(d["15m"]) < 300:
            continue
        res = fb.analyze(d, t, dp)
        s = res.get("setup")
        if s and s["key"] not in seen:
            seen.add(s["key"])
            sigs.append({"t": t, "setup": s})
        if log_every and i and i % log_every == 0:
            print(f"  {sym}: {i}/{len(ts)} steps, {len(sigs)} signals", flush=True)
    return sigs


# ======================= trade simulation =======================
def simulate(sig, m5, sym, cost_mult, variant, fill):
    """Trade one signal on the M5 candles after the alert. Returns dict with net R."""
    O, H, L, C, idx = m5.open.values, m5.high.values, m5.low.values, m5.close.values, m5.index
    n = len(O)
    s, d = sig["setup"], sig["setup"]["dir"]
    half, slip = SPREAD[sym] * cost_mult / 2, SLIP[sym] * cost_mult
    comm = COMMISSION[sym] * cost_mult
    SL = s["sl"]
    tp1, tp2, tp3 = (s["tp"][0][0], s["tp"][1][0], s["tp"][2][0])
    i0 = int(idx.searchsorted(sig["t"]))
    if i0 >= n - 2:
        return {"status": "nodata"}

    # --- entry ---
    if fill == "market":
        fp, j = O[i0] + d * (half + slip), i0
    else:
        fp, j = None, None
        for k in range(i0, min(i0 + LIMIT_WAIT_BARS, n)):
            if (d == 1 and L[k] + half <= s["entry"]) or (d == -1 and H[k] - half >= s["entry"]):
                fp, j = s["entry"], k
                break
            if d == 1 and (H[k] - half >= tp2 or L[k] - half <= SL):
                return {"status": "unfilled"}
            if d == -1 and (L[k] + half <= tp2 or H[k] + half >= SL):
                return {"status": "unfilled"}
        if fp is None:
            return {"status": "unfilled"}
    R = d * (fp - SL)
    if R <= 0 or d * (tp2 - fp) <= 0:
        return {"status": "skipped"}                    # already past the stop or the target

    # --- management ---
    targets = [(tp2, 1.0)] if variant == "V1" else [(tp1, 1 / 3), (tp2, 1 / 3), (tp3, 1 / 3)]
    rem, r_tot, sl_now, k_exit, hit = 1.0, 0.0, SL, j, 0
    for k in range(j, min(j + MAX_HOLD_BARS, n)):
        k_exit = k
        adverse = L[k] - half if d == 1 else H[k] + half
        favour = H[k] - half if d == 1 else L[k] + half
        if d * (adverse - sl_now) <= 0:                 # stop first (worst case inside a bar)
            r_tot += rem * d * ((sl_now - d * slip) - fp) / R
            rem = 0.0
            break
        while targets and d * (favour - targets[0][0]) >= 0:
            tp, frac = targets.pop(0)
            r_tot += frac * d * (tp - fp) / R
            rem -= frac
            hit += 1
            if variant == "V2" and hit == 1:
                sl_now = fp                              # breakeven after TP1
        if rem <= 1e-9:
            rem = 0.0
            break
    else:
        k_exit = min(j + MAX_HOLD_BARS, n) - 1
    if rem > 1e-9:                                       # timeout: close at market
        r_tot += rem * d * ((C[k_exit] - d * half) - fp) / R
    r_tot -= comm / R                                    # commission in R terms
    return {"status": "filled", "r": r_tot, "rr_plan": d * (tp2 - fp) / R, "t_exit": idx[k_exit], "hit_tp": hit}


def build_trades(sym, sigs, m5):
    """Simulate every signal in every scenario; one open trade per market (based on base/V1/market)."""
    rows, busy_until = [], None
    for sg in sigs:
        ref = simulate(sg, m5, sym, 1.0, "V1", "market")
        if busy_until is not None and sg["t"] < busy_until:
            continue
        if ref.get("status") == "filled":
            busy_until = ref["t_exit"]
        s = sg["setup"]
        for cname, cm in COST_SCENARIOS.items():
            for v in VARIANTS:
                for f in FILLS:
                    r = simulate(sg, m5, sym, cm, v, f)
                    rows.append({"sym": sym, "t": sg["t"], "dir": s["dir"], "conf": s["confidence"],
                                 "cost": cname, "variant": v, "fill": f, "status": r.get("status"),
                                 "r": r.get("r", np.nan), "rr_plan": r.get("rr_plan", np.nan),
                                 "t_exit": r.get("t_exit", pd.NaT), "hit_tp": r.get("hit_tp", np.nan)})
    return pd.DataFrame(rows)


def cmd_replay(a):
    sym = a.symbol
    m5, info = get_history(sym, a.years, a.source)
    first, last = m5.index[0], m5.index[-1]
    got_years = (last - first) / (365 * DAY)
    print(f"{sym}: {len(m5)} M5 candles, {first:%Y-%m-%d} -> {last:%Y-%m-%d} ({got_years:.2f} years)")
    start = first + pd.Timedelta(days=14)               # warm-up for H4 / H1 structure
    sigs = collect_signals(sym, m5, start.ceil("h"), last - pd.Timedelta(hours=1), a.step)
    print(f"{sym}: {len(sigs)} signals")
    df = build_trades(sym, sigs, m5)
    df.to_csv(f"bt_trades_{sym}.csv", index=False)
    json.dump({"sym": sym, "years_requested": a.years, "years_got": round(got_years, 2),
               "start": str(start), "end": str(last), "signals": len(sigs), "mode": fb.MODE, "step_min": a.step, **info},
              open(f"bt_meta_{sym}.json", "w"))


# ======================= statistics + verdict =======================
def stats(r, rr_plan, cost_r, months):
    r = np.asarray(r, float)
    n = len(r)
    if n == 0:
        return None
    wins, losses = r[r > 0], r[r <= 0]
    eq = np.cumsum(r)
    dd = float(np.max(np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]))
    hit = float((r > 0).mean())
    avg_rr = float(np.nanmean(rr_plan)) if len(rr_plan) else np.nan
    be_plan = (1 + float(np.nanmean(cost_r))) / (avg_rr + 1) if avg_rr > 0 else np.nan
    aw, al = (wins.mean() if len(wins) else 0.0), (-losses.mean() if len(losses) else 0.0)
    be_real = al / (aw + al) if (aw + al) > 0 else np.nan
    rng = np.random.default_rng(0)
    boot = rng.choice(r, size=(5000, n), replace=True).mean(axis=1) if n >= 2 else np.array([r.mean()])
    return {"n": n, "per_month": n / months if months else np.nan, "hit": hit, "be_plan": be_plan, "be_real": be_real,
            "avg_r": float(r.mean()), "ci_lo": float(np.percentile(boot, 5)), "pf": (wins.sum() / -losses.sum()) if losses.sum() < 0 else np.inf,
            "dd_r": dd, "avg_cost_r": float(np.nanmean(cost_r)), "avg_rr_plan": avg_rr}


def verdict(st):
    if st is None or st["n"] < 30:
        return "TOO FEW TRADES to judge (need at least 30, ideally 100+). Run a longer history before drawing any conclusion."
    if st["avg_r"] <= 0:
        return ("NO EDGE after costs -> STOP. The strategy loses money on average. "
                "Do not trade it live, and do not 'fix' it by loosening the filters.")
    if st["hit"] < st["be_plan"]:
        return "Hit rate is BELOW break-even -> STOP. Profits on paper, but not enough to beat costs."
    if st["n"] >= 100 and st["ci_lo"] > 0:
        return "EDGE supported by this history (95% confidence the average R is positive). Still paper trade before real money."
    return ("INCONCLUSIVE: average R is positive but could be luck (confidence range includes zero). "
            "Do not risk real money on this result.")


def cmd_report(a):
    files = sorted(glob.glob("bt_trades_*.csv"))
    if not files:
        msg = ("📊 SMC backtest FAILED: none of the 10 market jobs produced results. "
               "Open the Backtest run on GitHub, tap a red job, and read the last lines of the "
               "'Run python backtest.py replay' step. Most often the price download is being refused.")
        print(msg)
        tok, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
        if tok and chat:
            import requests
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": chat, "text": msg}, timeout=20)
        return
    df = pd.concat([pd.read_csv(f, parse_dates=["t", "t_exit"]) for f in files])
    metas = [json.load(open(f)) for f in sorted(glob.glob("bt_meta_*.json"))]
    yrs = [m["years_got"] for m in metas]
    span_years = min(yrs) if yrs else 0
    months = max(span_years * 12 - 0.5, 1)
    mode, step = (metas[0]["mode"], metas[0]["step_min"]) if metas else ("?", "?")

    def pick(cost, v, f):
        x = df[(df.cost == cost) & (df.variant == v) & (df.fill == f)]
        return x

    def combo(cost, v, f):
        x = pick(cost, v, f)
        done = x[x.status == "filled"].copy()
        if done.empty:
            return None, x
        g = pick("gross", v, f)
        g = g[g.status == "filled"][["sym", "t", "r"]].rename(columns={"r": "r_gross"})
        done = done.merge(g, on=["sym", "t"], how="left").sort_values("t_exit")   # chronological, for drawdown
        cost_r = (done["r_gross"] - done["r"]).fillna(0).values
        return stats(done["r"].values, done["rr_plan"].values, cost_r, months), x

    lines = []
    sources = sorted({m.get("source", "deriv") for m in metas})
    diffs = [m["overlap_diff"] for m in metas if m.get("overlap_diff") is not None]
    hdr = f"📊 SMC backtest | mode {mode} | {span_years:.1f} years of M5 data ({'/'.join(sources)}) | {len(files)} markets | step {step} min"
    lines.append(hdr)
    gaps = sum(m.get("missing_days", 0) for m in metas)
    if gaps:
        lines.append(f"Note: {gaps} trading days (all markets together) could not be downloaded and are missing from the history.")
    if diffs:
        lines.append(f"Data check vs Deriv's recent candles: median price difference up to {max(diffs):.3%} (tiny = good).")
    if span_years < 3:
        lines.append(f"⚠️ Only {span_years:.1f} years of history were available, below the 3-year target. Treat results as weak evidence.")
    head_st, head_x = combo("base", "V1", "market")
    lines.append("")
    lines.append("HEADLINE: all-out at TP2 or stop, market entry on the alert, base costs")
    if head_st:
        s = head_st
        lines.append(f"Trades {s['n']} (~{s['per_month']:.1f}/month) | hit rate {s['hit']:.1%} | break-even hit rate {s['be_plan']:.1%}")
        lines.append(f"Avg R {s['avg_r']:+.3f} (95% low bound {s['ci_lo']:+.3f}) | profit factor {s['pf']:.2f} | max drawdown {s['dd_r']:.1f}R (~{s['dd_r']:.0f}% at 1% risk)")
        lines.append(f"Avg planned R:R at fill {s['avg_rr_plan']:.2f} | avg cost {s['avg_cost_r']:.3f}R per trade")
    lines.append("VERDICT: " + verdict(head_st))
    lines.append("")
    lines.append("Other scenarios (avg R | hit | break-even | trades):")
    for cost in ("gross", "base", "stress"):
        for v in VARIANTS:
            for f in FILLS:
                st, x = combo(cost, v, f)
                if st is None:
                    continue
                fillrate = (x.status == "filled").mean()
                extra = f" fill {fillrate:.0%}" if f == "limit" else ""
                tag = {"V1": "all@TP2", "V2": "1/3 scale-out"}[v]
                lines.append(f"{cost:6s} {tag:13s} {f:6s}: {st['avg_r']:+.3f} | {st['hit']:.0%} | {st['be_plan']:.0%} | {st['n']}{extra}")
    lines.append("")
    lines.append("Per market (headline scenario): trades, avg R")
    if head_st:
        for sym, g in head_x[head_x.status == "filled"].groupby("sym"):
            lines.append(f"{sym}: {len(g)} trades, {g['r'].mean():+.2f}R")
    lines.append("")
    lines.append("Costs are ASSUMED typical retail spreads + slippage. 'Gross' = no costs. A strategy that only works with zero costs has no tradeable edge.")
    msg = "\n".join(lines)
    print(msg)
    open("bt_report.txt", "w").write(msg)
    tok, chat = os.getenv("TG_TOKEN"), os.getenv("TG_CHAT_ID")
    if tok and chat:
        import requests
        for part in (msg[i:i + 3800] for i in range(0, len(msg), 3800)):
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": chat, "text": part}, timeout=20)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("replay")
    r.add_argument("--symbol", required=True, choices=list(fb.SYMBOLS))
    r.add_argument("--years", type=float, default=3)
    r.add_argument("--source", choices=["auto", "dukascopy", "deriv"], default="auto")
    r.add_argument("--step", type=int, default=60, help="minutes between checks (live bot checks every 15)")
    sp.add_parser("report")
    a = ap.parse_args()
    cmd_replay(a) if a.cmd == "replay" else cmd_report(a)
