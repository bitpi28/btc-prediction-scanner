"""
BTC 15-Min Prediction Market Scanner v7
Rich data logging edition.

Captures everything needed to statistically answer all 25 questions:
  - Candle mechanics (Q1-6, Q12-15)
  - Indicator calibration (Q7-11)
  - Settlement window behavior (Q12-15)
  - Market pricing edges (Q16-19)
  - Structural edges (Q20-22)

Two log files:
  candle_log.csv    — one row per candle, open + close + indicators + outcome
  snapshot_log.csv  — one row per 5-second cycle, full price/position data

Usage:
  py btc_scanner.py                  # run scanner
  py btc_scanner.py --calibration    # print calibration curve
  py btc_scanner.py --yes-price 0.35 # enable EV display
"""

import urllib.request
import urllib.error
import json
import math
import time
import sys
import os
import csv
import argparse
import threading
from datetime import datetime, timezone
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────
INTERVAL    = 15 * 60
REFRESH     = 5
SCORE_BUY   = 62
SCORE_SELL  = 38
MIN_CANDLES = 30

CANDLE_LOG   = "candle_log.csv"    # one row per candle
SNAPSHOT_LOG = "snapshot_log.csv"  # one row per 5s cycle

COINBASE_TICKER  = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"
COINBASE_CANDLES = "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=900"

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

# ── Fetch ─────────────────────────────────────────────────────────────────────
def fetch(url, retries=3, backoff=2):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=8) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(backoff ** (attempt + 1))
            else:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(backoff)
    raise Exception(f"Failed after {retries} retries: {url}")

# ── Precision open-price thread ───────────────────────────────────────────────
_open_lock             = threading.Lock()
candle_open_ref        = None
candle_open_ts_ref     = None
candle_open_dt_ref     = None
candle_open_latency_ms = None

def expected_candle_open_ts():
    now = int(time.time())
    return now - (now % INTERVAL)

def _fetch_open_price(target_ts):
    global candle_open_ref, candle_open_ts_ref, candle_open_dt_ref, candle_open_latency_ms
    t0 = time.time()
    try:
        tick  = fetch(COINBASE_TICKER, retries=3, backoff=1)
        price = float(tick["price"])
        ms    = int((time.time() - t0) * 1000)
        with _open_lock:
            candle_open_ref        = price
            candle_open_ts_ref     = target_ts
            candle_open_dt_ref     = datetime.fromtimestamp(target_ts, tz=timezone.utc)
            candle_open_latency_ms = ms
    except Exception:
        pass

def _open_watcher():
    while True:
        now       = time.time()
        next_open = now - (now % INTERVAL) + INTERVAL
        sleep_for = next_open - now
        if sleep_for > 0.05:
            time.sleep(sleep_for - 0.02)
        while time.time() < next_open:
            time.sleep(0.001)
        target_ts = int(next_open)
        threading.Thread(target=_fetch_open_price, args=(target_ts,), daemon=True).start()

def start_open_watcher():
    threading.Thread(target=_open_watcher, daemon=True).start()

# ── Candle cache ──────────────────────────────────────────────────────────────
candle_cache     = None
cached_candle_ts = None

def get_candles():
    global candle_cache, cached_candle_ts
    expected_ts = expected_candle_open_ts()
    if cached_candle_ts == expected_ts and candle_cache is not None:
        return candle_cache, False
    try:
        raw = fetch(COINBASE_CANDLES)
        raw.sort(key=lambda c: c[0])
        cur_ts = int(raw[-1][0])
        if cur_ts >= expected_ts:
            candle_cache     = raw
            cached_candle_ts = cur_ts
            return candle_cache, False
        else:
            candle_cache = raw
            return candle_cache, True
    except Exception:
        return (candle_cache, True) if candle_cache is not None else (None, True)

# ── Indicators ────────────────────────────────────────────────────────────────
def calc_ema(data, period):
    if len(data) < period:
        return [data[0]] * len(data)
    k    = 2 / (period + 1)
    seed = sum(data[:period]) / period
    out  = [None] * (period - 1) + [seed]
    for i in range(period, len(data)):
        out.append(data[i] * k + out[-1] * (1 - k))
    return out

def calc_rsi(closes, period=14):
    if len(closes) < period + 2:
        return [50.0] * len(closes)
    g = l = 0
    for i in range(1, period + 1):
        d = closes[i] - closes[i-1]
        if d > 0: g += d
        else:     l -= d
    ag, al = g / period, l / period
    vals = [100 - 100 / (1 + ag / (al or 1e-9))]
    for i in range(period + 1, len(closes)):
        d  = closes[i] - closes[i-1]
        ag = (ag*(period-1) + (d if d > 0 else 0)) / period
        al = (al*(period-1) + (-d if d < 0 else 0)) / period
        vals.append(100 - 100 / (1 + ag / (al or 1e-9)))
    return vals

def calc_macd(closes):
    if len(closes) < 35:
        return 0, 0
    e12  = calc_ema(closes, 12)
    e26  = calc_ema(closes, 26)
    line = [a - b for a, b in zip(e12, e26) if a is not None and b is not None]
    sig  = calc_ema(line, 9)
    hist = [l - s for l, s in zip(line, sig) if s is not None]
    return (hist[-1], hist[-2]) if len(hist) >= 2 else (0, 0)

def calc_bollinger(closes, period=20, mult=2):
    if len(closes) < period:
        return closes[-1]*1.02, closes[-1]*0.98
    s    = closes[-period:]
    mean = sum(s) / period
    std  = math.sqrt(sum((x-mean)**2 for x in s) / period)
    return mean + mult*std, mean - mult*std

def calc_atr(candles, period=14):
    """Average True Range — measures volatility."""
    if len(candles) < period + 1:
        return 0
    trs = []
    for i in range(1, len(candles)):
        high  = float(candles[i][2])
        low   = float(candles[i][1])
        prev  = float(candles[i-1][4])
        trs.append(max(high - low, abs(high - prev), abs(low - prev)))
    return sum(trs[-period:]) / period

# ── Score ─────────────────────────────────────────────────────────────────────
def compute_score(rsi_now, bull, fresh, macd_bull, hist, bb_pct, above50, mom_bull):
    score = 50
    if rsi_now < 30:    score += 20
    elif rsi_now < 45:  score += 10
    elif rsi_now > 70:  score -= 20
    elif rsi_now > 60:  score -= 8
    if bull:            score += 10
    if fresh:           score += 8
    elif not bull:      score -= 10
    if macd_bull:       score += 12
    else:               score -= 10
    if bb_pct < 0.20:   score += 14
    elif bb_pct < 0.35: score += 7
    elif bb_pct > 0.85: score -= 14
    elif bb_pct > 0.70: score -= 7
    if above50:         score += 6
    else:               score -= 6
    if mom_bull:        score += 6
    else:               score -= 6
    return max(0, min(100, round(score)))

# ── Calibration ───────────────────────────────────────────────────────────────
def load_calibration():
    if not os.path.exists(CANDLE_LOG):
        return None
    buckets = defaultdict(lambda: {"yes": 0, "total": 0})
    try:
        with open(CANDLE_LOG, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("actual_side") in ("YES", "NO"):
                    score  = int(float(row["score_at_open"]))
                    bucket = (score // 10) * 10
                    buckets[bucket]["total"] += 1
                    if row["actual_side"] == "YES":
                        buckets[bucket]["yes"] += 1
    except Exception:
        return None
    if sum(b["total"] for b in buckets.values()) < 50:
        return None
    return {k: v["yes"] / v["total"] for k, v in buckets.items() if v["total"] >= 5}

def score_to_prob(score, cal_map):
    if cal_map is None:
        return score / 100.0
    bucket = (score // 10) * 10
    for delta in range(0, 100, 10):
        for b in [bucket - delta, bucket + delta]:
            if b in cal_map:
                return cal_map[b]
    return score / 100.0

# ── Log schemas ───────────────────────────────────────────────────────────────
CANDLE_FIELDS = [
    # Identity
    "candle_open_ts", "candle_open_utc",

    # Open price capture
    "candle_open_price", "open_latency_ms",

    # Indicators at open (Q7, Q8)
    "score_at_open", "rsi_at_open", "ema_cross_at_open", "macd_hist_at_open",
    "bb_pct_at_open", "above_ema50_at_open", "momentum_at_open",
    "prev_candle_direction",        # Q9
    "prev_candle_range",            # Q10
    "prev_candle_close_pct",        # Q10 — how big was the move as % of price

    # Volatility context (Q20)
    "atr_at_open",
    "candle_range_vs_atr",          # filled at close: actual range / ATR

    # Time of day (Q11)
    "hour_utc",
    "weekday",

    # Snapshot prices at key moments (Q1-6, Q12-15)
    "price_at_2min",                # first 2 min direction (Q14, Q15)
    "price_at_halfpoint",           # 7:30 mark (Q5, Q6)
    "price_at_13min",               # 1 min before settlement (Q3, Q19)
    "side_at_2min",                 # above/below open at 2 min
    "side_at_halfpoint",            # above/below open at 7:30
    "side_at_13min",                # above/below open at 13 min
    "pct_from_open_at_2min",
    "pct_from_open_at_halfpoint",
    "pct_from_open_at_13min",

    # Settlement window (Q2, Q3, Q12, Q13)
    "price_at_settlement_start",    # price when last 60s begins
    "side_at_settlement_start",
    "spread_at_settlement_start",   # bid/ask spread (Q13)
    "settlement_avg",               # running avg of last 60s snapshots
    "settlement_sample_count",      # how many 5s samples we got in window

    # Contract price (Q16-19, Q21)
    "contract_yes_price_at_open",
    "contract_yes_price_at_13min",

    # Outcome
    "actual_side",                  # YES or NO
    "correct",                      # 1 or 0
    "candle_close_price",
    "candle_total_range",
]

SNAPSHOT_FIELDS = [
    # Identity
    "ts", "utc",
    "candle_open_ts",
    "secs_into_candle",
    "secs_remaining",

    # Price
    "price", "bid", "ask", "spread",
    "candle_open_price",
    "diff_from_open",
    "pct_from_open",
    "currently_above_open",

    # Candle range so far
    "candle_high_so_far",
    "candle_low_so_far",
    "range_so_far",

    # Score + indicators
    "score", "rsi", "ema_cross", "macd_hist", "bb_pct", "above_ema50", "momentum",

    # Contract
    "contract_yes_price",

    # Settlement tracking
    "in_settlement_window",         # 1 if last 60s
    "settlement_running_avg",       # running avg of prices in settlement window
]

# ── Log state ─────────────────────────────────────────────────────────────────
logged_candles      = {}   # candle_ts -> candle row dict (built up over the candle)
pending_settlement  = {}   # candle_ts -> settlement samples list
candle_high_tracker = {}   # candle_ts -> running high
candle_low_tracker  = {}   # candle_ts -> running low

def ensure_logs():
    for path, fields in [(CANDLE_LOG, CANDLE_FIELDS), (SNAPSHOT_LOG, SNAPSHOT_FIELDS)]:
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()

def _safe_write(path, fields, row):
    try:
        with open(path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
    except PermissionError:
        pass

def _safe_rewrite(path, fields, rows):
    try:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    except PermissionError:
        pass

def init_candle_row(candle_ts, candle_open, latency_ms, indicators, score,
                    contract_yes_price, prev_candle, atr, hour_utc, weekday):
    """Create the candle log row at interval open. Many fields filled in later."""
    if candle_ts in logged_candles:
        return

    prev_dir   = "UP" if float(prev_candle[4]) >= float(prev_candle[3]) else "DOWN"
    prev_range = float(prev_candle[2]) - float(prev_candle[1])
    prev_pct   = prev_range / float(prev_candle[3]) * 100 if float(prev_candle[3]) else 0

    row = {f: "" for f in CANDLE_FIELDS}
    row.update({
        "candle_open_ts":              candle_ts,
        "candle_open_utc":             datetime.fromtimestamp(candle_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "candle_open_price":           round(candle_open, 2),
        "open_latency_ms":             latency_ms if latency_ms else "",
        "score_at_open":               score,
        "rsi_at_open":                 round(indicators["rsi"], 2),
        "ema_cross_at_open":           1 if indicators["bull"] else 0,
        "macd_hist_at_open":           round(indicators["hist"], 4),
        "bb_pct_at_open":              round(indicators["bb_pct"], 4),
        "above_ema50_at_open":         1 if indicators["above50"] else 0,
        "momentum_at_open":            1 if indicators["mom_bull"] else 0,
        "prev_candle_direction":       prev_dir,
        "prev_candle_range":           round(prev_range, 2),
        "prev_candle_close_pct":       round(prev_pct, 4),
        "atr_at_open":                 round(atr, 2),
        "hour_utc":                    hour_utc,
        "weekday":                     weekday,
        "contract_yes_price_at_open":  contract_yes_price if contract_yes_price else "",
    })
    logged_candles[candle_ts]     = row
    pending_settlement[candle_ts] = []
    candle_high_tracker[candle_ts] = candle_open
    candle_low_tracker[candle_ts]  = candle_open
    _safe_write(CANDLE_LOG, CANDLE_FIELDS, row)

def update_candle_snapshot(candle_ts, secs_in, price, candle_open,
                            bid, ask, contract_yes_price):
    """
    Called every 5-second cycle. Records key-moment snapshots and
    tracks settlement window samples.
    """
    if candle_ts not in logged_candles:
        return

    row  = logged_candles[candle_ts]
    diff = price - candle_open
    pct  = (diff / candle_open) * 100 if candle_open else 0
    side = "YES" if price >= candle_open else "NO"

    # Update running high/low
    candle_high_tracker[candle_ts] = max(candle_high_tracker.get(candle_ts, price), price)
    candle_low_tracker[candle_ts]  = min(candle_low_tracker.get(candle_ts, price), price)

    # Key moment snapshots
    if 120 <= secs_in < 125 and not row.get("price_at_2min"):    # ~2 min
        row["price_at_2min"]           = round(price, 2)
        row["side_at_2min"]            = side
        row["pct_from_open_at_2min"]   = round(pct, 4)

    if 450 <= secs_in < 455 and not row.get("price_at_halfpoint"):  # ~7:30
        row["price_at_halfpoint"]           = round(price, 2)
        row["side_at_halfpoint"]            = side
        row["pct_from_open_at_halfpoint"]   = round(pct, 4)

    if 780 <= secs_in < 785 and not row.get("price_at_13min"):   # ~13 min
        row["price_at_13min"]           = round(price, 2)
        row["side_at_13min"]            = side
        row["pct_from_open_at_13min"]   = round(pct, 4)
        row["contract_yes_price_at_13min"] = contract_yes_price if contract_yes_price else ""

    # Settlement window (last 60 seconds = secs 840-900)
    in_settlement = secs_in >= 840
    if in_settlement:
        if not row.get("price_at_settlement_start"):
            row["price_at_settlement_start"] = round(price, 2)
            row["side_at_settlement_start"]  = side
            row["spread_at_settlement_start"] = round(ask - bid, 2) if ask and bid else ""
        pending_settlement[candle_ts].append(price)
        samples = pending_settlement[candle_ts]
        row["settlement_avg"]          = round(sum(samples) / len(samples), 2)
        row["settlement_sample_count"] = len(samples)

def close_candle(candle_ts, candle_open, close_price):
    """Called when next candle opens. Fills in outcome fields."""
    if candle_ts not in logged_candles:
        return

    actual_side = "YES" if close_price >= candle_open else "NO"
    pred_score  = logged_candles[candle_ts].get("score_at_open", 50)
    predicted   = "YES" if int(pred_score) >= SCORE_BUY else ("NO" if int(pred_score) <= SCORE_SELL else "SKIP")
    correct     = "1" if predicted == actual_side else ("0" if predicted != "SKIP" else "")

    high  = candle_high_tracker.get(candle_ts, close_price)
    low   = candle_low_tracker.get(candle_ts, close_price)
    atr   = float(logged_candles[candle_ts].get("atr_at_open") or 0)
    total_range = round(high - low, 2)

    logged_candles[candle_ts].update({
        "actual_side":        actual_side,
        "correct":            correct,
        "candle_close_price": round(close_price, 2),
        "candle_total_range": total_range,
        "candle_range_vs_atr": round(total_range / atr, 4) if atr else "",
    })

    # Rewrite the matching row in candle_log.csv
    try:
        rows = []
        with open(CANDLE_LOG, newline="") as f:
            rows = list(csv.DictReader(f))
        updated = False
        for r in rows:
            if str(r.get("candle_open_ts")) == str(candle_ts) and r.get("actual_side") == "":
                r.update(logged_candles[candle_ts])
                updated = True
        if updated:
            _safe_rewrite(CANDLE_LOG, CANDLE_FIELDS, rows)
    except Exception:
        pass

    # Cleanup
    for d in [logged_candles, pending_settlement, candle_high_tracker, candle_low_tracker]:
        d.pop(candle_ts, None)

def write_snapshot(candle_ts, secs_in, price, bid, ask, candle_open,
                   score, indicators, contract_yes_price,
                   candle_high, candle_low, in_settlement, settlement_avg):
    """Write one row to snapshot_log.csv every 5 seconds."""
    now = datetime.now(tz=timezone.utc)
    diff = price - candle_open
    pct  = (diff / candle_open * 100) if candle_open else 0
    row = {
        "ts":                   int(time.time()),
        "utc":                  now.strftime("%H:%M:%S"),
        "candle_open_ts":       candle_ts,
        "secs_into_candle":     secs_in,
        "secs_remaining":       INTERVAL - secs_in,
        "price":                round(price, 2),
        "bid":                  round(bid, 2),
        "ask":                  round(ask, 2),
        "spread":               round(ask - bid, 2),
        "candle_open_price":    round(candle_open, 2),
        "diff_from_open":       round(diff, 2),
        "pct_from_open":        round(pct, 4),
        "currently_above_open": 1 if price >= candle_open else 0,
        "candle_high_so_far":   round(candle_high, 2),
        "candle_low_so_far":    round(candle_low, 2),
        "range_so_far":         round(candle_high - candle_low, 2),
        "score":                score,
        "rsi":                  round(indicators["rsi"], 2),
        "ema_cross":            1 if indicators["bull"] else 0,
        "macd_hist":            round(indicators["hist"], 4),
        "bb_pct":               round(indicators["bb_pct"], 4),
        "above_ema50":          1 if indicators["above50"] else 0,
        "momentum":             1 if indicators["mom_bull"] else 0,
        "contract_yes_price":   contract_yes_price if contract_yes_price else "",
        "in_settlement_window": 1 if in_settlement else 0,
        "settlement_running_avg": round(settlement_avg, 2) if settlement_avg else "",
    }
    _safe_write(SNAPSHOT_LOG, SNAPSHOT_FIELDS, row)

def backfill_unsettled():
    """On startup, settle any candle_log rows that are missing outcomes."""
    if not os.path.exists(CANDLE_LOG):
        return
    try:
        with open(CANDLE_LOG, newline="") as f:
            rows = list(csv.DictReader(f))
        needs = [r for r in rows if r.get("actual_side") == "" and r.get("candle_open_ts")]
        if not needs:
            return
        raw = fetch(COINBASE_CANDLES + "&limit=300", retries=2, backoff=1)
        raw.sort(key=lambda c: c[0])
        candle_map = {int(c[0]): c for c in raw}
        updated = False
        for row in rows:
            if row.get("actual_side") != "" or not row.get("candle_open_ts"):
                continue
            ts = int(float(row["candle_open_ts"]))
            if ts in candle_map:
                c           = candle_map[ts]
                open_p      = float(row["candle_open_price"]) if row.get("candle_open_price") else float(c[3])
                close_p     = float(c[4])
                high_p      = float(c[2])
                low_p       = float(c[1])
                actual_side = "YES" if close_p >= open_p else "NO"
                pred_score  = int(float(row.get("score_at_open") or 50))
                predicted   = "YES" if pred_score >= SCORE_BUY else ("NO" if pred_score <= SCORE_SELL else "SKIP")
                row["actual_side"]        = actual_side
                row["correct"]            = "1" if predicted == actual_side else ("0" if predicted != "SKIP" else "")
                row["candle_close_price"] = round(close_p, 2)
                row["candle_total_range"] = round(high_p - low_p, 2)
                updated = True
        if updated:
            _safe_rewrite(CANDLE_LOG, CANDLE_FIELDS, rows)
            n = sum(1 for r in rows if r.get("correct") in ("0","1"))
            print(green(f"  Backfilled — {n} settled rows in {CANDLE_LOG}"))
    except Exception as e:
        print(amber(f"  Backfill warning: {e}"))

# ── Colors ────────────────────────────────────────────────────────────────────
def clr(t, c): return f"\033[{c}m{t}\033[0m"
def green(t):  return clr(t, "92")
def red(t):    return clr(t, "91")
def amber(t):  return clr(t, "93")
def blue(t):   return clr(t, "96")
def bold(t):   return clr(t, "1")
def dim(t):    return clr(t, "2")
def bggr(t):   return clr(t, "42;30")
def bgrd(t):   return clr(t, "41;97")
def bgam(t):   return clr(t, "43;30")

def pill(label, signal):
    if signal == "buy":    return green(f"[{label}]")
    elif signal == "sell": return red(f"[{label}]")
    else:                  return dim(f"[{label}]")

def score_bar(score, width=24):
    filled = round(score / 100 * width)
    fc = "92" if score >= SCORE_BUY else ("91" if score <= SCORE_SELL else "93")
    return clr("█" * filled, fc) + clr("░" * (width - filled), "2")

def progress_bar(pct, width=24):
    filled = round(pct * width)
    return clr("▓" * filled, "96") + clr("░" * (width - filled), "2")

def clear(): os.system("cls" if os.name == "nt" else "clear")

def seconds_elapsed():   return int(time.time()) % INTERVAL
def seconds_remaining(): return INTERVAL - seconds_elapsed()
def fmt_countdown(s):
    m, s = divmod(s, 60)
    return f"{m:02d}:{s:02d}"

def get_hit_rate():
    if not os.path.exists(CANDLE_LOG):
        return None, None, None
    total = correct = 0
    try:
        with open(CANDLE_LOG, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("correct") in ("0", "1"):
                    total += 1
                    correct += int(row["correct"])
    except Exception:
        return None, None, None
    return (correct, total, correct/total) if total else (None, None, None)

def print_calibration():
    if not os.path.exists(CANDLE_LOG):
        print(f"No {CANDLE_LOG} found. Run the scanner first."); return
    buckets = defaultdict(lambda: {"yes": 0, "total": 0})
    with open(CANDLE_LOG, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("actual_side") in ("YES", "NO"):
                try:
                    score  = int(float(row["score_at_open"]))
                    bucket = (score // 10) * 10
                    buckets[bucket]["total"] += 1
                    if row["actual_side"] == "YES":
                        buckets[bucket]["yes"] += 1
                except Exception:
                    pass
    total_rows = sum(b["total"] for b in buckets.values())
    if total_rows < 10:
        print(f"Only {total_rows} settled outcomes. Need ~50+ for meaningful calibration."); return
    print(f"\n{'─'*54}")
    print(f"  Calibration report  ({total_rows} settled outcomes)")
    print(f"{'─'*54}")
    print(f"  {'Score bucket':<16} {'Actual YES%':>12} {'Count':>8}  Bar")
    print(f"{'─'*54}")
    for bucket in sorted(buckets.keys()):
        b = buckets[bucket]
        if not b["total"]: continue
        pct  = b["yes"] / b["total"]
        bar  = "█" * round(pct * 20)
        flag = "  ← edge?" if abs(pct - 0.5) > 0.1 else ""
        print(f"  {f'{bucket}-{bucket+9}':<16} {pct*100:>11.1f}% {b['total']:>8}  {bar}{flag}")
    print(f"{'─'*54}")
    print("  Flat ~50% = no edge. Deviation from 50% = potential signal.")
    print(f"\n  Raw data in {CANDLE_LOG} and {SNAPSHOT_LOG}")
    print("  Share these CSVs with Ben for deeper analysis.\n")

# ── Main state ────────────────────────────────────────────────────────────────
last_candle_ts        = None
candle_initialized_ts = None

def run(cal_map, contract_price_yes=None):
    global last_candle_ts, candle_initialized_ts

    # Live ticker
    try:
        tick  = fetch(COINBASE_TICKER)
        price = float(tick["price"])
        bid   = float(tick["bid"])
        ask   = float(tick["ask"])
    except Exception as e:
        print(red(f"  Ticker error: {e}")); return

    # Candles
    candles, is_stale = get_candles()
    if candles is None:
        print(amber("  Waiting for initial candle data...")); return

    expected_ts = expected_candle_open_ts()
    cur_ts      = int(candles[-1][0])
    closed      = candles if (is_stale or cur_ts < expected_ts) else candles[:-1]
    closes      = [float(c[4]) for c in closed]

    if len(closes) < MIN_CANDLES:
        print(amber(f"  Building history... {len(closes)}/{MIN_CANDLES} candles")); return

    # Detect candle rollover — close out previous candle
    if last_candle_ts is not None and last_candle_ts != expected_ts and not is_stale:
        prev = candles[-2] if len(candles) >= 2 else candles[-1]
        close_candle(last_candle_ts, float(prev[3]), float(prev[4]))

    last_candle_ts = expected_ts

    # Open ref
    with _open_lock:
        have_open   = candle_open_ref is not None and candle_open_ts_ref == expected_ts
        candle_open = candle_open_ref if have_open else price
        open_dt     = candle_open_dt_ref if have_open else datetime.fromtimestamp(expected_ts, tz=timezone.utc)
        latency_ms  = candle_open_latency_ms if have_open else None
        open_source = f"thread ({latency_ms}ms)" if have_open else "live price"

    # Indicators
    rsi_now      = calc_rsi(closes)[-1]
    e9           = calc_ema(closes, 9)
    e21          = calc_ema(closes, 21)
    e50          = calc_ema(closes, 50)
    E9           = next((v for v in reversed(e9)  if v is not None), closes[-1])
    E21          = next((v for v in reversed(e21) if v is not None), closes[-1])
    E50          = next((v for v in reversed(e50) if v is not None), closes[-1])
    E9p          = next((v for v in reversed(e9[:-1])  if v is not None), E9)
    bull         = E9 > E21
    fresh        = (E9 > E21) and (E9p <= E21)
    hist, phist  = calc_macd(closes)
    macd_bull    = hist > 0 and hist > phist
    bb_u, bb_l   = calc_bollinger(closes)
    bb_range     = bb_u - bb_l
    bb_pct       = max(0, min(1, (price - bb_l) / bb_range)) if bb_range else 0.5
    above50      = price > E50
    mom_bull     = closes[-1] > closes[-3] if len(closes) >= 3 else True
    mom_pct      = (closes[-1] - closes[-3]) / closes[-3] * 100 if len(closes) >= 3 else 0
    prev_c       = closed[-2] if len(closed) >= 2 else closed[-1]
    prev_bull    = float(prev_c[4]) >= float(prev_c[3])
    atr          = calc_atr(closed)

    indicators = {"rsi": rsi_now, "bull": bull, "fresh": fresh,
                  "hist": hist, "macd_bull": macd_bull,
                  "bb_pct": bb_pct, "above50": above50, "mom_bull": mom_bull}

    score          = compute_score(rsi_now, bull, fresh, macd_bull, hist, bb_pct, above50, mom_bull)
    p_yes          = score_to_prob(score, cal_map)
    has_calib      = cal_map is not None
    predicted_side = "YES" if score >= SCORE_BUY else ("NO" if score <= SCORE_SELL else "SKIP")
    ev             = (p_yes - contract_price_yes) if contract_price_yes is not None else None

    secs_in   = seconds_elapsed()
    secs_left = seconds_remaining()
    pct_done  = secs_in / INTERVAL
    in_settlement = secs_in >= 840

    # ── Logging ───────────────────────────────────────────────────────────────
    # Init candle row on first cycle of new interval
    if candle_initialized_ts != expected_ts and len(closed) >= 2:
        dt    = datetime.fromtimestamp(expected_ts, tz=timezone.utc)
        init_candle_row(
            candle_ts=expected_ts, candle_open=candle_open,
            latency_ms=latency_ms, indicators=indicators, score=score,
            contract_yes_price=contract_price_yes, prev_candle=closed[-1],
            atr=atr, hour_utc=dt.hour, weekday=dt.strftime("%A")
        )
        candle_initialized_ts = expected_ts

    # Update snapshot fields in candle row
    settlement_samples = pending_settlement.get(expected_ts, [])
    settlement_avg     = sum(settlement_samples)/len(settlement_samples) if settlement_samples else None
    update_candle_snapshot(expected_ts, secs_in, price, candle_open,
                           bid, ask, contract_price_yes)

    # Track running high/low for display
    candle_high = candle_high_tracker.get(expected_ts, price)
    candle_low  = candle_low_tracker.get(expected_ts, price)

    # Write 5-second snapshot row
    write_snapshot(
        candle_ts=expected_ts, secs_in=secs_in, price=price,
        bid=bid, ask=ask, candle_open=candle_open,
        score=score, indicators=indicators,
        contract_yes_price=contract_price_yes,
        candle_high=candle_high, candle_low=candle_low,
        in_settlement=in_settlement, settlement_avg=settlement_avg
    )

    diff_from_open = price - candle_open
    pct_from_open  = (diff_from_open / candle_open) * 100
    currently_up   = price > candle_open
    correct_n, total_n, hit_rate = get_hit_rate()

    # ── Draw ──────────────────────────────────────────────────────────────────
    clear()
    W  = 66
    ts = datetime.now().strftime("%H:%M:%S")

    print()
    print(bold("  ₿  BTC/USD — Robinhood 15-Min Prediction Scanner") + dim(f"   {ts}"))
    print(dim("  " + "─" * (W-2)))

    price_color = green(f"${price:,.2f}") if currently_up else red(f"${price:,.2f}")
    spread      = ask - bid
    print(f"  Live price  {bold(price_color)}   {dim(f'bid {bid:,.2f}  ask {ask:,.2f}  spread {spread:.2f}')}")

    if hit_rate is not None:
        hr_color = green if hit_rate >= 0.55 else (amber if hit_rate >= 0.48 else red)
        sig_note = dim("  ⚠ need 50+ for significance") if total_n < 50 else ""
        print(f"  {dim('Hit rate:')}  {hr_color(f'{hit_rate*100:.1f}%')}  {dim(f'({correct_n}/{total_n} settled)')}{sig_note}")
    else:
        print(dim("  Hit rate: logging... (0 settled outcomes yet)"))
    print()

    # ══ CONTRACT BOX ══════════════════════════════════════════════════════════
    print("  " + "═" * (W-2))
    print(bold("  CURRENT 15-MIN CONTRACT"))
    open_time_str = open_dt.strftime('%H:%M:%S UTC') if open_dt else ""
    print(f"  Candle opened at:  {bold(blue(f'${candle_open:,.2f}'))}   {dim(open_time_str)}  {dim(f'({open_source})')}")

    arrow  = green(f"▲ +${diff_from_open:,.2f}  (+{pct_from_open:.3f}%)") if currently_up else red(f"▼ -${abs(diff_from_open):,.2f}  ({pct_from_open:.3f}%)")
    status = bggr("  ABOVE OPEN — currently YES  ") if currently_up else bgrd("  BELOW OPEN — currently NO   ")
    print(f"  vs open:           {arrow}")
    print(f"  Contract status:   {status}")
    print()

    timer_color = green if secs_left > 180 else (amber if secs_left > 60 else red)
    print(f"  Candle progress:   [{progress_bar(pct_done)}]  {dim(f'{secs_in}s elapsed')}")
    print(f"  Time remaining:    {timer_color(bold(fmt_countdown(secs_left)))}  {dim('until next candle open')}")
    if in_settlement:
        samples = pending_settlement.get(expected_ts, [])
        avg_str = f"${settlement_avg:,.2f}" if settlement_avg else "..."
        avg_side = "YES" if settlement_avg and settlement_avg >= candle_open else "NO"
        avg_color = green if avg_side == "YES" else red
        print(f"  {bgrd('  ⚠  SETTLEMENT WINDOW  ')}  avg so far: {avg_color(bold(avg_str))}  {dim(f'({len(samples)} samples)')}")
    print(f"  Candle range:      {dim(f'H: ${candle_high:,.2f}   L: ${candle_low:,.2f}   Range: ${candle_high-candle_low:,.2f}')}")
    print("  " + "═" * (W-2))
    print()

    # ══ SIGNAL ════════════════════════════════════════════════════════════════
    if score >= SCORE_BUY:
        banner = bggr(f"  ✅  BET YES (UP)    Score: {score}/100  ")
        desc   = green("  Indicators favor price staying ABOVE candle open")
    elif score <= SCORE_SELL:
        banner = bgrd(f"  ❌  BET NO (DOWN)   Score: {score}/100  ")
        desc   = red("  Indicators favor price falling BELOW candle open")
    else:
        banner = bgam(f"  ⚠   TOO CLOSE / SKIP   Score: {score}/100  ")
        desc   = amber("  Not enough edge — consider skipping this contract")

    print(f"  {banner}")
    print(desc)
    print(f"  [{score_bar(score)}] {score}/100")
    print()

    calib_note = "" if has_calib else dim("  (uncalibrated — needs 50+ outcomes)")
    p_color    = green if p_yes >= 0.60 else (red if p_yes <= 0.40 else amber)
    print(f"  P(YES):  {p_color(bold(f'{p_yes*100:.1f}%'))}{calib_note}")

    if ev is not None:
        ev_color = green if ev > 0.05 else (red if ev < -0.05 else amber)
        ev_label = "POSITIVE EDGE" if ev > 0.05 else ("NEGATIVE EDGE" if ev < -0.05 else "MARGINAL")
        print(f"  EV:      {ev_color(bold(f'{ev:+.3f}'))}  {ev_color(ev_label)}  {dim(f'(P_model {p_yes:.2f} − P_market {contract_price_yes:.2f})')}")
    else:
        print(dim("  EV:      pass --yes-price 0.XX to compute"))
    print()

    # ══ INDICATORS ════════════════════════════════════════════════════════════
    print(dim("  Indicators (15-min, closed candles)"))
    print(dim("  " + "─" * (W-2)))

    rsi_sig = "buy" if rsi_now < 30 else ("sell" if rsi_now > 70 else "neutral")
    rsi_lbl = "Oversold" if rsi_now < 30 else ("Overbought" if rsi_now > 70 else "Neutral")
    print(f"  {'RSI (14)':<28} {rsi_now:>6.1f}    {pill(rsi_lbl, rsi_sig)}")

    ema_sig = "buy" if bull else "sell"
    ema_lbl = "Fresh cross!" if fresh else ("Bullish" if bull else "Bearish")
    print(f"  {'EMA 9 / EMA 21':<28} {'9>21' if bull else '9<21':>6}    {pill(ema_lbl, ema_sig)}")

    macd_sig = "buy" if macd_bull else "sell"
    macd_lbl = "Rising" if macd_bull else ("Fading" if hist > 0 else "Bearish")
    print(f"  {'MACD histogram':<28} {hist:>+6.2f}    {pill(macd_lbl, macd_sig)}")

    bb_sig = "buy" if bb_pct < 0.25 else ("sell" if bb_pct > 0.75 else "neutral")
    bb_lbl = "Near low" if bb_pct < 0.25 else ("Near top" if bb_pct > 0.75 else "Mid-range")
    print(f"  {'Bollinger %B':<28} {bb_pct*100:>5.0f}%    {pill(bb_lbl, bb_sig)}")

    t50_sig = "buy" if above50 else "sell"
    print(f"  {'Price vs EMA 50':<28} {'$'+f'{E50:,.0f}':>6}    {pill('Above' if above50 else 'Below', t50_sig)}")

    mom_sig = "buy" if mom_bull else "sell"
    print(f"  {'3-candle momentum':<28} {mom_pct:>+5.2f}%    {pill('Up' if mom_bull else 'Down', mom_sig)}")

    prev_sig = "buy" if prev_bull else "sell"
    print(f"  {'Prev candle direction':<28} {'▲' if prev_bull else '▼':>6}    {pill('Bullish' if prev_bull else 'Bearish', prev_sig)}")

    cu_str = green("▲ YES") if currently_up else red("▼ NO")
    print(f"  {'Live vs open (info only)':<28} {cu_str:>6}    {dim('[not in score]')}")

    print()
    print(dim(f"  Logging: {CANDLE_LOG}  +  {SNAPSHOT_LOG}  |  v7  |  Ctrl+C to stop"))
    print(dim("  ⚠  Not financial advice. Manage your risk on every contract.\n"))

# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="BTC 15-min prediction scanner v7")
    parser.add_argument("--calibration", action="store_true")
    parser.add_argument("--yes-price",   type=float, default=None)
    args = parser.parse_args()

    if args.calibration:
        print_calibration(); return

    cal_map = load_calibration()
    ensure_logs()

    print(bold("\n  BTC 15-Min Prediction Scanner v7"))
    print(dim("  Rich data logging — capturing everything for statistical analysis"))
    print(dim(f"  Candle log:   {CANDLE_LOG}"))
    print(dim(f"  Snapshot log: {SNAPSHOT_LOG}  (one row per 5s)"))
    print()
    print(dim("  Checking for unsettled outcomes..."))
    backfill_unsettled()

    if cal_map:
        print(green(f"  Calibration map loaded"))
    else:
        print(amber("  No calibration yet — P(YES) = score/100 proxy"))
    if args.yes_price:
        print(blue(f"  EV mode: YES contract price = {args.yes_price}"))

    start_open_watcher()
    now       = time.time()
    next_open = now - (now % INTERVAL) + INTERVAL
    m, s      = divmod(int(next_open - now), 60)
    print(green(f"  Open watcher started — next capture in {m:02d}:{s:02d}"))
    print(dim("\n  Starting... Ctrl+C to stop\n"))

    while True:
        try:
            run(cal_map, contract_price_yes=args.yes_price)
            cal_map = load_calibration()
        except KeyboardInterrupt:
            print(dim("\n  Stopped.\n"))
            sys.exit(0)
        except Exception as e:
            clear()
            print(amber(f"\n  Error: {e}"))
            print(dim("  Retrying in 5s...\n"))
        time.sleep(REFRESH)

if __name__ == "__main__":
    main()
