"""
BTC 15-Min Prediction Market Scanner v2
Based on analysis by Ben's Claude — implements Tier 1-4 improvements.

Usage:
  py btc_scanner.py                  # Coinbase (default, closest to BRTI)
  py btc_scanner.py --source kraken  # Kraken feed
  py btc_scanner.py --backtest       # Run calibration backtest on logged data
  py btc_scanner.py --calibration    # Print calibration curve from outcomes.csv

Strategy reminder (Ben's framing):
  Edge = disagreement between model P(YES) and market-implied probability.
  Contract price $0.30 => market says 30% chance. If model says 65%, EV is positive.
  This only works if the model is CALIBRATED — 65% must mean YES happens ~65% of the time.
  The outcome logger (outcomes.csv) is what lets you measure and prove that.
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
from datetime import datetime, timezone
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────
INTERVAL       = 15 * 60   # 900 seconds
REFRESH        = 5         # seconds between refreshes
CANDLE_TTL     = 20        # max seconds before forcing candle re-fetch
SCORE_BUY      = 62        # score threshold for BET YES
SCORE_SELL     = 38        # score threshold for BET NO
MIN_CANDLES    = 30        # minimum closed candles needed for indicators
LOG_FILE       = "outcomes.csv"

# Per-source config
SOURCES = {
    "coinbase": {
        "candles_url": "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=900",
        "ticker_url":  "https://api.exchange.coinbase.com/products/BTC-USD/ticker",
        "label":       "Coinbase (BRTI proxy)",
        # Coinbase candle format: [timestamp, low, high, open, close, volume]
        "ts":  0, "low": 1, "high": 2, "open": 3, "close": 4, "vol": 5,
        "newest_first": True,
    },
    "kraken": {
        "candles_url": "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=15",
        "ticker_url":  "https://api.kraken.com/0/public/Ticker?pair=XBTUSD",
        "label":       "Kraken",
        # Kraken candle format: [timestamp, open, high, low, close, vwap, volume, count]
        "ts":  0, "open": 1, "high": 2, "low": 3, "close": 4, "vol": 6,
        "newest_first": False,
    },
}

HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}

# ── Fetch with retry/backoff ──────────────────────────────────────────────────
def fetch(url, retries=3, backoff=2):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = backoff ** (attempt + 1)
                time.sleep(wait)
            else:
                raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(backoff)
    raise Exception(f"Failed after {retries} retries: {url}")

# ── Indicators ────────────────────────────────────────────────────────────────
def calc_ema(data, period):
    """EMA seeded with SMA of first `period` values (more accurate than data[0])."""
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
    """Standard MACD: signal EMA runs over full MACD line (not a sliced subset)."""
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

# ── Scoring (Ben finding #5: currently_up removed from score) ─────────────────
def compute_score(rsi_now, bull, fresh, macd_bull, hist, bb_pct, above50, mom_bull):
    """
    Returns 0-100 score based only on lagging indicators from closed candles.
    currently_up is intentionally excluded — it conflates position with prediction
    and dominates the score late in the candle, wrecking calibration.
    """
    score = 50
    # RSI
    if rsi_now < 30:    score += 20
    elif rsi_now < 45:  score += 10
    elif rsi_now > 70:  score -= 20
    elif rsi_now > 60:  score -= 8
    # EMA cross
    if bull:            score += 10
    if fresh:           score += 8
    elif not bull:      score -= 10
    # MACD
    if macd_bull:       score += 12
    else:               score -= 10
    # Bollinger
    if bb_pct < 0.20:   score += 14
    elif bb_pct < 0.35: score += 7
    elif bb_pct > 0.85: score -= 14
    elif bb_pct > 0.70: score -= 7
    # EMA 50
    if above50:         score += 6
    else:               score -= 6
    # Momentum
    if mom_bull:        score += 6
    else:               score -= 6
    return max(0, min(100, round(score)))

# ── Calibration: score → estimated P(YES) ─────────────────────────────────────
def load_calibration():
    """
    Reads outcomes.csv and returns a dict mapping score bucket -> observed YES rate.
    Buckets: 0-9, 10-19, ..., 90-100.
    Returns None if not enough data.
    """
    if not os.path.exists(LOG_FILE):
        return None
    buckets = defaultdict(lambda: {"yes": 0, "total": 0})
    with open(LOG_FILE, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("actual_side") in ("YES", "NO"):
                try:
                    score  = int(float(row["score"]))
                    bucket = (score // 10) * 10
                    buckets[bucket]["total"] += 1
                    if row["actual_side"] == "YES":
                        buckets[bucket]["yes"] += 1
                except (ValueError, KeyError):
                    pass
    if sum(b["total"] for b in buckets.values()) < 50:
        return None  # not enough data yet
    return {k: v["yes"] / v["total"] for k, v in buckets.items() if v["total"] >= 5}

def score_to_prob(score, cal_map):
    """Map raw score to calibrated P(YES). Falls back to score/100 if no data."""
    if cal_map is None:
        return score / 100.0
    bucket = (score // 10) * 10
    # Find nearest bucket with data
    for delta in range(0, 100, 10):
        for b in [bucket - delta, bucket + delta]:
            if b in cal_map:
                return cal_map[b]
    return score / 100.0

# ── Outcome logger ────────────────────────────────────────────────────────────
logged_this_candle   = {}    # candle_ts -> logged row index
pending_settlements  = {}    # candle_ts -> {row data awaiting actual_side}

LOG_FIELDS = [
    "logged_at", "candle_open_ts", "candle_open", "score",
    "rsi", "ema_cross", "macd_hist", "bb_pct", "above_ema50", "momentum",
    "predicted_side", "contract_price_yes",
    "actual_side", "correct"
]

def ensure_log():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()

def log_prediction(candle_ts, candle_open, score, indicators, predicted_side, contract_price_yes=None):
    """Log a prediction at candle open. actual_side filled in later."""
    if candle_ts in logged_this_candle:
        return
    ensure_log()
    row = {
        "logged_at":         datetime.now(tz=timezone.utc).isoformat(),
        "candle_open_ts":    candle_ts,
        "candle_open":       round(candle_open, 2),
        "score":             score,
        "rsi":               round(indicators["rsi"], 2),
        "ema_cross":         1 if indicators["bull"] else 0,
        "macd_hist":         round(indicators["hist"], 4),
        "bb_pct":            round(indicators["bb_pct"], 4),
        "above_ema50":       1 if indicators["above50"] else 0,
        "momentum":          1 if indicators["mom_bull"] else 0,
        "predicted_side":    predicted_side,
        "contract_price_yes": contract_price_yes if contract_price_yes else "",
        "actual_side":       "",
        "correct":           "",
    }
    with open(LOG_FILE, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)
    logged_this_candle[candle_ts] = True
    pending_settlements[candle_ts] = {"candle_open": candle_open, "predicted_side": predicted_side}

def settle_previous_candle(prev_candle_ts, prev_candle_close, prev_candle_open):
    """When a new candle opens, fill in actual_side for the previous candle's log row."""
    if prev_candle_ts not in pending_settlements:
        return
    actual_side = "YES" if prev_candle_close >= prev_candle_open else "NO"
    pred        = pending_settlements[prev_candle_ts]["predicted_side"]
    correct     = "1" if pred == actual_side else "0"

    # Rewrite the matching row in the CSV
    rows = []
    updated = False
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not updated and str(row["candle_open_ts"]) == str(prev_candle_ts) and row["actual_side"] == "":
                    row["actual_side"] = actual_side
                    row["correct"]     = correct
                    updated            = True
                rows.append(row)
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    del pending_settlements[prev_candle_ts]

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

# ── Candle timing ─────────────────────────────────────────────────────────────
def expected_candle_open_ts():
    now = int(time.time())
    return now - (now % INTERVAL)

def seconds_elapsed():
    return int(time.time()) % INTERVAL

def seconds_remaining():
    return INTERVAL - seconds_elapsed()

def fmt_countdown(secs):
    m, s = divmod(secs, 60)
    return f"{m:02d}:{s:02d}"

# ── Candle cache ──────────────────────────────────────────────────────────────
candle_cache      = None
cached_candle_ts  = None
last_prev_ts      = None   # track previous candle for settlement

def get_candles(src):
    global candle_cache, cached_candle_ts
    expected_ts = expected_candle_open_ts()
    if candle_cache is None or cached_candle_ts != expected_ts:
        raw = fetch(src["candles_url"])

        # Kraken wraps in result dict
        if isinstance(raw, dict) and "result" in raw:
            result = raw["result"]
            key    = [k for k in result if k != "last"][0]
            raw    = result[key]

        raw = [[float(x) if i > 0 else int(x) for i, x in enumerate(c)] for c in raw]

        # Normalise to ascending order
        if src["newest_first"]:
            raw.sort(key=lambda c: c[src["ts"]])
        else:
            raw.sort(key=lambda c: c[src["ts"]])

        # Validate current candle timestamp
        cur_ts = int(raw[-1][src["ts"]])
        if cur_ts < expected_ts:
            # Exchange lagging — synthesise current candle stub from ticker
            return None, raw

        candle_cache     = raw
        cached_candle_ts = cur_ts
    return candle_cache, None

# ── Hit rate summary from log ─────────────────────────────────────────────────
def get_hit_rate():
    if not os.path.exists(LOG_FILE):
        return None, None, None
    total = correct = 0
    with open(LOG_FILE, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("correct") in ("0", "1"):
                total += 1
                correct += int(row["correct"])
    if total == 0:
        return None, None, None
    return correct, total, correct / total

# ── Calibration report (--calibration flag) ───────────────────────────────────
def print_calibration():
    if not os.path.exists(LOG_FILE):
        print("No outcomes.csv found. Run the scanner for a while first."); return
    buckets = defaultdict(lambda: {"yes": 0, "total": 0})
    with open(LOG_FILE, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("actual_side") in ("YES", "NO"):
                try:
                    score  = int(float(row["score"]))
                    bucket = (score // 10) * 10
                    buckets[bucket]["total"] += 1
                    if row["actual_side"] == "YES":
                        buckets[bucket]["yes"] += 1
                except (ValueError, KeyError):
                    pass
    total_rows = sum(b["total"] for b in buckets.values())
    if total_rows < 10:
        print(f"Only {total_rows} settled outcomes so far. Need ~50+ for meaningful calibration.")
        return
    print(f"\n{'─'*54}")
    print(f"  Calibration report  ({total_rows} settled outcomes)")
    print(f"{'─'*54}")
    print(f"  {'Score bucket':<16} {'Actual YES%':>12} {'Count':>8}  {'Bar'}")
    print(f"{'─'*54}")
    for bucket in sorted(buckets.keys()):
        b   = buckets[bucket]
        if b["total"] == 0: continue
        pct = b["yes"] / b["total"]
        bar = "█" * round(pct * 20)
        flag = "  ← edge?" if abs(pct - 0.5) > 0.1 else ""
        print(f"  {f'{bucket}-{bucket+9}':<16} {pct*100:>11.1f}% {b['total']:>8}  {bar}{flag}")
    print(f"{'─'*54}")
    print("  Perfectly calibrated model: each row's % matches its score bucket.")
    print("  Flat ~50% across all buckets = no edge at this horizon.\n")

# ── Main render ───────────────────────────────────────────────────────────────
def run(src, cal_map, contract_price_yes=None):
    global last_prev_ts

    # Live ticker
    try:
        if src == SOURCES["coinbase"]:
            tick  = fetch(src["ticker_url"])
            price = float(tick["price"])
            bid   = float(tick["bid"])
            ask   = float(tick["ask"])
        else:
            tick_data = fetch(src["ticker_url"])
            tick  = tick_data["result"]["XXBTZUSD"]
            price = float(tick["c"][0])
            bid   = float(tick["b"][0])
            ask   = float(tick["a"][0])
    except Exception as e:
        print(red(f"  Ticker error: {e}")); return

    # Candles
    try:
        candles, lagging = get_candles(src)
        if candles is None:
            clear()
            print()
            print(bold("  ₿  BTC/USD — Robinhood 15-Min Prediction Scanner"))
            print()
            print(amber("  ⟳  New candle just opened — waiting for exchange to confirm..."))
            print(dim(f"  Expected: {datetime.fromtimestamp(expected_candle_open_ts(), tz=timezone.utc).strftime('%H:%M UTC')}"))
            print(dim("  Retrying in 5s..."))
            return
    except Exception as e:
        print(red(f"  Candle error: {e}")); return

    f      = src  # field index map
    cur    = candles[-1]
    cur_ts = int(cur[f["ts"]])
    candle_open = float(cur[f["open"]])
    candle_high = float(cur[f["high"]])
    candle_low  = float(cur[f["low"]])
    candle_open_dt = datetime.fromtimestamp(cur_ts, tz=timezone.utc)

    # Settle previous candle when a new one opens
    if last_prev_ts is not None and last_prev_ts != cur_ts and len(candles) >= 2:
        prev = candles[-2]
        settle_previous_candle(last_prev_ts, float(prev[f["close"]]), float(prev[f["open"]]))
    last_prev_ts = cur_ts

    diff_from_open = price - candle_open
    pct_from_open  = (diff_from_open / candle_open) * 100
    currently_up   = price > candle_open

    secs_left = seconds_remaining()
    secs_in   = seconds_elapsed()
    pct_done  = secs_in / INTERVAL

    # ── Indicators (closed candles only) ──────────────────────────────────────
    closed = candles[:-1]
    closes = [float(c[f["close"]]) for c in closed]

    if len(closes) < MIN_CANDLES:
        print(amber(f"  Building history... {len(closes)}/{MIN_CANDLES} candles"))
        return

    rsi_vals     = calc_rsi(closes)
    rsi_now      = rsi_vals[-1]
    e9           = calc_ema(closes, 9)
    e21          = calc_ema(closes, 21)
    e50          = calc_ema(closes, 50)
    E9           = next((v for v in reversed(e9)  if v is not None), closes[-1])
    E21          = next((v for v in reversed(e21) if v is not None), closes[-1])
    E50          = next((v for v in reversed(e50) if v is not None), closes[-1])
    E9p          = next((v for v in reversed(e9[:-1])  if v is not None), E9)
    E21p         = next((v for v in reversed(e21[:-1]) if v is not None), E21)
    bull         = E9 > E21
    fresh        = (E9 > E21) and (E9p <= E21p)
    hist, phist  = calc_macd(closes)
    macd_bull    = hist > 0 and hist > phist
    bb_u, bb_l   = calc_bollinger(closes)
    bb_range     = bb_u - bb_l
    bb_pct       = max(0, min(1, (price - bb_l) / bb_range)) if bb_range else 0.5
    above50      = price > E50
    mom_bull     = closes[-1] > closes[-3] if len(closes) >= 3 else True
    mom_pct      = (closes[-1] - closes[-3]) / closes[-3] * 100 if len(closes) >= 3 else 0
    prev_c       = candles[-2]
    prev_bull    = float(prev_c[f["close"]]) >= float(prev_c[f["open"]])

    indicators = {
        "rsi": rsi_now, "bull": bull, "fresh": fresh,
        "hist": hist, "macd_bull": macd_bull,
        "bb_pct": bb_pct, "above50": above50, "mom_bull": mom_bull
    }

    score = compute_score(rsi_now, bull, fresh, macd_bull, hist, bb_pct, above50, mom_bull)

    # Calibrated probability (falls back to score/100 if no data yet)
    p_yes     = score_to_prob(score, cal_map)
    has_calib = cal_map is not None

    # EV calculation (only if contract price provided)
    ev = None
    if contract_price_yes is not None:
        p_market = contract_price_yes          # contract price IS the market probability
        ev       = p_yes - p_market            # positive = bet YES has edge

    # Predicted side (based on score, not EV — EV needs market price)
    predicted_side = "YES" if score >= SCORE_BUY else ("NO" if score <= SCORE_SELL else "SKIP")

    # Log this candle's prediction (once per candle open)
    if predicted_side != "SKIP":
        log_prediction(cur_ts, candle_open, score, indicators, predicted_side, contract_price_yes)

    # Hit rate from log
    correct_n, total_n, hit_rate = get_hit_rate()

    # ── Draw ──────────────────────────────────────────────────────────────────
    clear()
    W  = 64
    ts = datetime.now().strftime("%H:%M:%S")

    print()
    print(bold("  ₿  BTC/USD — Robinhood 15-Min Prediction Scanner") + dim(f"   {ts}"))
    print(dim("  " + "─" * (W-2)))

    spread      = ask - bid
    price_color = green(f"${price:,.2f}") if currently_up else red(f"${price:,.2f}")
    print(f"  Live price  {bold(price_color)}   {dim(f'bid {bid:,.2f}  ask {ask:,.2f}  spread {spread:.2f}')}")

    # Hit rate display
    if hit_rate is not None:
        hr_color = green if hit_rate >= 0.55 else (amber if hit_rate >= 0.48 else red)
        print(f"  {dim('Hit rate:')}  {hr_color(f'{hit_rate*100:.1f}%')}  {dim(f'({correct_n}/{total_n} settled)')}" +
              (dim("  ⚠ need 50+ for significance") if total_n < 50 else ""))
    else:
        print(dim(f"  Hit rate: logging... (0 settled outcomes yet)"))
    print()

    # ══ CONTRACT BOX ══════════════════════════════════════════════════════════
    print("  " + "═" * (W-2))
    print(bold("  CURRENT 15-MIN CONTRACT"))
    print(f"  Candle opened at:  {bold(blue(f'${candle_open:,.2f}'))}   {dim(candle_open_dt.strftime('%H:%M UTC'))}  {dim(f'(~BRTI proxy, not official)')}")

    arrow  = green(f"▲ +${diff_from_open:,.2f}  (+{pct_from_open:.3f}%)") if currently_up else red(f"▼ -${abs(diff_from_open):,.2f}  ({pct_from_open:.3f}%)")
    status = bggr("  ABOVE OPEN — currently YES  ") if currently_up else bgrd("  BELOW OPEN — currently NO   ")
    print(f"  vs open:           {arrow}")
    print(f"  Contract status:   {status}")
    print()

    timer_color = green if secs_left > 180 else (amber if secs_left > 60 else red)
    print(f"  Candle progress:   [{progress_bar(pct_done)}]  {dim(f'{secs_in}s elapsed')}")
    print(f"  Time remaining:    {timer_color(bold(fmt_countdown(secs_left)))}  {dim('until next candle open')}")
    print(f"  Candle range:      {dim(f'H: ${candle_high:,.2f}   L: ${candle_low:,.2f}   Range: ${candle_high-candle_low:,.2f}')}")
    print("  " + "═" * (W-2))
    print()

    # ══ SIGNAL + EV ═══════════════════════════════════════════════════════════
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

    # Probability row
    calib_note = "" if has_calib else dim("  (uncalibrated — score/100 proxy)")
    p_color    = green if p_yes >= 0.60 else (red if p_yes <= 0.40 else amber)
    print(f"  P(YES):  {p_color(bold(f'{p_yes*100:.1f}%'))}{calib_note}")

    # EV row
    if ev is not None:
        ev_color = green if ev > 0.05 else (red if ev < -0.05 else amber)
        ev_label = "POSITIVE EDGE" if ev > 0.05 else ("NEGATIVE EDGE" if ev < -0.05 else "MARGINAL")
        print(f"  EV:      {ev_color(bold(f'{ev:+.3f}'))}  {ev_color(ev_label)}  {dim(f'(P_model {p_yes:.2f} − P_market {contract_price_yes:.2f})')}")
    else:
        print(dim("  EV:      enter contract YES price below to compute"))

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

    # currently_up shown as INFO only — no longer in score
    cu_str = green("▲ YES") if currently_up else red("▼ NO")
    print(f"  {'Live vs open (info only)':<28} {cu_str:>6}    {dim('[not in score]')}")

    print()
    print(dim(f"  Logging to {LOG_FILE}  |  {src['label']}  |  Ctrl+C to stop"))
    print(dim("  ⚠  Not financial advice. Manage your risk on every contract.\n"))

# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="BTC 15-min prediction scanner")
    parser.add_argument("--source",      choices=["coinbase", "kraken"], default="coinbase")
    parser.add_argument("--calibration", action="store_true", help="Print calibration report and exit")
    parser.add_argument("--yes-price",   type=float, default=None,
                        help="Current YES contract price (0-1) for EV calculation e.g. --yes-price 0.35")
    args = parser.parse_args()

    if args.calibration:
        print_calibration()
        return

    src     = SOURCES[args.source]
    cal_map = load_calibration()

    ensure_log()
    print(bold(f"\n  Starting scanner ({src['label']})... Ctrl+C to stop."))
    if cal_map:
        print(green(f"  Calibration map loaded from {LOG_FILE}"))
    else:
        print(amber(f"  No calibration data yet — P(YES) shown as score/100 proxy"))
    if args.yes_price:
        print(blue(f"  EV mode: YES contract price = {args.yes_price}"))
    print()

    while True:
        try:
            run(src, cal_map, contract_price_yes=args.yes_price)
            # Reload calibration periodically as new outcomes are logged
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