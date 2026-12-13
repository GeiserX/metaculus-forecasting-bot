"""
Market Pulse: forecasts for the market-series questions of the Metaculus Market Pulse
tournaments (https://www.metaculus.com/tournament/market-pulse-26q4/).

These questions ask for the level of a market series at the end of a two-week period (10-year
Treasury yield, high-yield spread), its maximum over the period (VIX), or the difference between
two assets' returns over the period. Prices are close to a random walk, so the forecast that scores
best is mostly about the width and shape of the distribution, not a story about direction. This
module builds that distribution from the series' own history with no LLM call:

- spread questions: filtered historical simulation. Past daily returns of the two assets are
  divided by their volatility at the time, resampled in pairs (which keeps their correlation),
  scaled to today's volatility and compounded over the period's trading days;
- level questions: the same simulation on daily changes (log changes for the spread);
- VIX maximum: the history of "highest intraday VIX over the next N trading days, relative to the
  close before", weighted toward days when the VIX stood near today's level.

A question is forecast when the bot first sees it, and once more in the last REFRESH_HOURS before
it closes, because only the forecast standing at close is scored (spot scoring). Questions that
match no known series are left to the normal LLM pipeline (see main.py).
"""
from __future__ import annotations

import csv
import io
import logging
import math
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import requests

logger = logging.getLogger(__name__)

REFRESH_HOURS = 6  # late enough that a Friday 04:00 UTC close refreshes after Thursday's 17:00 New York close
NEW_YORK = ZoneInfo("America/New_York")
SIMULATIONS = 40_000
HISTORY_DAYS = 756  # about three years of daily data for the simulation residuals
EWMA_LAMBDA = 0.94
LONG_RUN_DAYS = 252
CAP = 16  # one day's squared move adds at most (4 sigma)^2 to the EWMA: a single jump does not set the width
VOL_BLEND = 0.5  # weight of the EWMA variance against the one-year variance
VIX_BANDWIDTH = 0.15  # in log VIX: how close a past day's level must be to count
PERCENTILES = [0.005, 0.01, 0.025, 0.05] + [i / 100 for i in range(10, 91, 5)] + [0.95, 0.975, 0.99, 0.995]

# NYSE full-day closures. Weekends are always closed.
US_MARKET_HOLIDAYS = {
    date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
    date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31),
    date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24),
}


@dataclass(frozen=True)
class Series:
    kind: str  # "spread", "level" or "vix_max"
    a: str = ""  # spread: Yahoo symbols; level: FRED series id
    b: str = ""
    log: bool = False  # level: simulate log changes instead of absolute changes
    live: str = ""  # level: Yahoo symbol whose moves since FRED's last date update the level


# Matched against the question text. Spreads resolve on Yahoo closes, levels on FRED, VIX on Cboe.
SERIES: list[tuple[str, Series]] = [
    (r"maximum intraday value of the VIX", Series("vix_max")),
    (r"ending value of the UST 10Y Yield", Series("level", "DGS10", live="^TNX")),
    (r"ICE BofA US High Yield Option-Adjusted Spread", Series("level", "BAMLH0A0HYM2", log=True)),
    (r"Nvidia's stock price returns exceed Microsoft's", Series("spread", "NVDA", "MSFT")),
    (r"Nvidia's stock price returns exceed Apple's", Series("spread", "NVDA", "AAPL")),
    (r"Nasdaq-100 Futures total price returns exceed S&P 500 Futures", Series("spread", "NQ=F", "ES=F")),
    (r"Gold Futures total price returns exceed S&P 500 Futures", Series("spread", "GC=F", "ES=F")),
    (r"Crude Oil Futures total price returns exceed S&P 500 Futures", Series("spread", "CL=F", "ES=F")),
]


def match_series(question_text: str) -> Series | None:
    for pattern, series in SERIES:
        if re.search(pattern, question_text, re.IGNORECASE):
            return series
    return None


################################ calendar ################################

def is_trading_day(d: date) -> bool:
    return d.weekday() < 5 and d not in US_MARKET_HOLIDAYS


def trading_days_between(start: date, end: date) -> int:
    """Trading days d with start < d <= end."""
    n, d = 0, start
    while d < end:
        d += timedelta(days=1)
        n += is_trading_day(d)
    return n


def last_trading_day_on_or_before(d: date) -> date:
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_PERIOD_RE = re.compile(r"([A-Za-z]{3})[a-z]*\.?\s*(\d{1,2})\s*[-–]\s*(?:([A-Za-z]{3})[a-z]*\.?\s*)?(\d{1,2})")


def parse_period(label: str, close_time: datetime) -> tuple[date, date]:
    """'Dec 7 - Dec 18' or 'Nov 9-20 (wider range)' -> (first day, last day) of the period.
    The year comes from the question's close time, which sits just before the period starts."""
    m = _PERIOD_RE.search(label)
    if not m:
        raise ValueError(f"no period in label {label!r}")
    m1, d1, m2, d2 = m.group(1).lower(), int(m.group(2)), (m.group(3) or m.group(1)).lower(), int(m.group(4))
    anchor = close_time.date()
    start = min(
        (date(y, _MONTHS[m1], d1) for y in (anchor.year - 1, anchor.year, anchor.year + 1)),
        key=lambda s: abs((s - anchor).days),
    )
    end = date(start.year, _MONTHS[m2], d2)
    if end < start:
        end = date(start.year + 1, _MONTHS[m2], d2)
    return start, end


################################ futures rolls ################################

# Yahoo's continuous futures series (ES=F, ...) follow the front contract through its last trading
# day and switch to the next contract on the following trading day. The switch adds the price gap
# between the two contracts (about +1% for ES on a quarterly roll) to that day's "return", and the
# questions resolve on these series. Gold is left out: Yahoo's GC=F switch day is irregular.
_MONTH_CODES = "FGHJKMNQUVXZ"
ROLLING = {"ES=F": ("ES", "CME", (3, 6, 9, 12)), "NQ=F": ("NQ", "CME", (3, 6, 9, 12)),
           "CL=F": ("CL", "NYM", tuple(range(1, 13)))}


def _third_friday(y: int, m: int) -> date:
    d = date(y, m, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def last_trade_day(root: str, y: int, m: int) -> date:
    """Last trading day of the contract for month m of year y."""
    if root == "CL":  # 3 business days before the 25th (or the business day before it) of the prior month
        py, pm = (y, m - 1) if m > 1 else (y - 1, 12)
        d = last_trading_day_on_or_before(date(py, pm, 25))
        for _ in range(3):
            d = last_trading_day_on_or_before(d - timedelta(days=1))
        return d
    return _third_friday(y, m)  # ES, NQ


def contract_rolls(symbol: str, after: date, until: date) -> list[tuple[date, str, str]]:
    """(Yahoo switch day, expiring contract, next contract) for switches in (after, until]."""
    if symbol not in ROLLING:
        return []
    root, exch, months = ROLLING[symbol]
    contracts = [(y, m) for y in (after.year - 1, after.year, after.year + 1) for m in months]
    out = []
    for i, (y, m) in enumerate(contracts[:-1]):
        switch = last_trade_day(root, y, m) + timedelta(days=1)
        while not is_trading_day(switch):
            switch += timedelta(days=1)
        if after < switch <= until:
            ny, nm = contracts[i + 1]
            out.append((switch, f"{root}{_MONTH_CODES[m - 1]}{y % 100:02d}.{exch}",
                        f"{root}{_MONTH_CODES[nm - 1]}{ny % 100:02d}.{exch}"))
    return out


def roll_gap_pp(symbol: str, p0: date, p1: date, now: datetime) -> tuple[float, str]:
    """Expected jump, in percentage points, that contract switches add to symbol's return over
    (p0, p1], measured as today's price gap between the two contracts."""
    total, notes = 0.0, []
    for switch, old, new in contract_rolls(symbol, p0, p1):
        try:
            a, b = yahoo_closes(old, now, years=1), yahoo_closes(new, now, years=1)
            day = max(set(a) & set(b))
            gap = 100 * (b[day] / a[day] - 1)
        except Exception as e:  # no contract prices: forecast without the shift rather than not at all
            logger.warning(f"no roll gap for {symbol} {old}->{new}: {e}")
            notes.append(f"{symbol} switches from {old} to {new} on {switch}, gap unknown")
            continue
        total += gap
        notes.append(f"{symbol} switches from {old} to {new} on {switch}, gap {gap:+.2f} pp on {day}")
    return total, "; ".join(notes)


################################ data ################################

_YAHOO_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}


def _completed_session_cutoff(now: datetime) -> date:
    """Last date whose daily bar is final: today after 17:00 New York, otherwise yesterday."""
    ny = now.astimezone(NEW_YORK)
    return ny.date() if ny.hour >= 17 else ny.date() - timedelta(days=1)


def yahoo_closes(symbol: str, now: datetime, years: int = 4) -> dict[date, float]:
    """Daily adjusted closes (plain closes for futures) by exchange-local date, completed days only."""
    end = int(now.timestamp())
    start = end - years * 366 * 86400
    r = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(symbol)}",
        params={"period1": start, "period2": end, "interval": "1d", "events": "div,splits"},
        headers=_YAHOO_HEADERS, timeout=30,
    )
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    tz = ZoneInfo(res["meta"].get("exchangeTimezoneName") or "America/New_York")  # not gmtoffset: that is today's, DST breaks it
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    close = res["indicators"]["quote"][0]["close"]
    values = adj if adj else close
    cutoff = _completed_session_cutoff(now)
    out = {}
    for ts, v in zip(res["timestamp"], values):
        d = datetime.fromtimestamp(ts, tz).date()
        if v is not None and d <= cutoff:
            out[d] = float(v)
    return out


def fred_series(series_id: str) -> dict[date, float]:
    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series_id}, timeout=30)
    r.raise_for_status()
    out = {}
    for row in csv.reader(io.StringIO(r.text)):
        if len(row) == 2 and row[1] not in ("", ".") and row[0][:1].isdigit():
            out[date.fromisoformat(row[0])] = float(row[1])
    return out


def cboe_vix() -> list[tuple[date, float, float]]:
    """(date, high, close) for every day since 1990, from Cboe's own history file."""
    r = requests.get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv", timeout=30)
    r.raise_for_status()
    out = []
    for row in csv.DictReader(io.StringIO(r.text)):
        mo, dd, yy = (int(x) for x in row["DATE"].split("/"))
        out.append((date(yy, mo, dd), float(row["HIGH"]), float(row["CLOSE"])))
    out.sort()
    return out


################################ models ################################

def _ewma_sigma(x: np.ndarray) -> np.ndarray:
    """sigma[t] is the volatility known before x[t] (seeded with the first 20 days)."""
    var = np.empty(len(x))
    var[0] = np.var(x[:20]) if len(x) >= 20 else np.var(x)
    for t in range(1, len(x)):
        var[t] = EWMA_LAMBDA * var[t - 1] + (1 - EWMA_LAMBDA) * min(x[t - 1] ** 2, CAP * var[t - 1])
    return np.sqrt(np.maximum(var, 1e-18))


def _residuals_and_sigma(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Standardised residuals of daily moves x, and the volatility to scale them to now."""
    sig = _ewma_sigma(x)
    z = x / sig
    z = z[-HISTORY_DAYS:]
    z = (z - z.mean()) / z.std()
    ewma_next = EWMA_LAMBDA * sig[-1] ** 2 + (1 - EWMA_LAMBDA) * min(x[-1] ** 2, CAP * sig[-1] ** 2)
    long_run = np.var(x[-LONG_RUN_DAYS:])
    return z, math.sqrt(VOL_BLEND * ewma_next + (1 - VOL_BLEND) * long_run)


def simulate_spread(a: dict[date, float], b: dict[date, float], days: int, rng: np.random.Generator) -> np.ndarray:
    """Samples of 100 * (return_a - return_b) over `days` trading days."""
    common = sorted(set(a) & set(b))
    pa = np.array([a[d] for d in common])
    pb = np.array([b[d] for d in common])
    ra, rb = pa[1:] / pa[:-1] - 1, pb[1:] / pb[:-1] - 1
    za, sa = _residuals_and_sigma(ra)
    zb, sb = _residuals_and_sigma(rb)
    idx = rng.integers(0, len(za), size=(SIMULATIONS, days))  # same days for both: keeps correlation
    ga = np.prod(1 + np.clip(sa * za[idx], -0.9, None), axis=1) - 1
    gb = np.prod(1 + np.clip(sb * zb[idx], -0.9, None), axis=1) - 1
    return 100 * (ga - gb)


def simulate_level(values: dict[date, float], start_value: float, days: int, log: bool,
                   rng: np.random.Generator) -> np.ndarray:
    """Samples of the series `days` trading days after start_value."""
    obs = np.array([values[d] for d in sorted(values)])
    x = np.diff(np.log(obs) if log else obs)
    z, s = _residuals_and_sigma(x)
    moves = s * z[rng.integers(0, len(z), size=(SIMULATIONS, max(days, 1)))].sum(axis=1)
    return start_value * np.exp(moves) if log else start_value + moves


def vix_max_quantiles(history: list[tuple[date, float, float]], gap: int, days: int,
                      probs: list[float]) -> tuple[float, list[float]]:
    """Quantiles of the highest intraday VIX over `days` trading days that start `gap` trading
    days after the last close in `history`. Returns (last close, quantiles)."""
    highs = np.array([h for _, h, _ in history])
    closes = np.array([c for _, _, c in history])
    v0 = closes[-1]
    n = len(closes) - gap - days
    window_max = np.array([highs[t + gap + 1: t + gap + days + 1].max() for t in range(n)])
    ratio = window_max / closes[:n]
    w = np.exp(-0.5 * ((np.log(closes[:n]) - math.log(v0)) / VIX_BANDWIDTH) ** 2)
    order = np.argsort(ratio)
    cw = np.cumsum(w[order]) / w.sum()
    return v0, [float(v0 * ratio[order][min(np.searchsorted(cw, p), n - 1)]) for p in probs]


################################ forecasting ################################

@dataclass
class MarketForecast:
    percentiles: list[tuple[float, float]]  # (probability, value)
    summary: str


def forecast_market_question(series: Series, label: str, close_time: datetime, now: datetime,
                             seed: int = 0) -> MarketForecast:
    start, end = parse_period(label, close_time)
    p0 = last_trading_day_on_or_before(start - timedelta(days=1))
    p1 = last_trading_day_on_or_before(end)
    days = trading_days_between(p0, p1)
    rng = np.random.default_rng(seed)

    if series.kind == "spread":
        a, b = yahoo_closes(series.a, now), yahoo_closes(series.b, now)
        shift_a, note_a = roll_gap_pp(series.a, p0, p1, now)
        shift_b, note_b = roll_gap_pp(series.b, p0, p1, now)
        samples = simulate_spread(a, b, days, rng) + shift_a - shift_b
        rolls = "; ".join(n for n in (note_a, note_b) if n)
        info = (f"{series.a} minus {series.b} returns from the {p0} close to the {p1} close "
                f"({days} trading days); data to {max(set(a) & set(b))}"
                + (f"; contract rolls inside the period: {rolls}" if rolls else ""))
        values = list(np.quantile(samples, PERCENTILES))
    elif series.kind == "level":
        obs = fred_series(series.a)
        last_day = max(obs)
        level = obs[last_day]
        note = ""
        if series.live:
            live = yahoo_closes(series.live, now)
            later = [d for d in live if d > last_day]
            if later and last_day in live:
                level += live[max(later)] - live[last_day]
                note = f", moved by {series.live} to {max(later)}"
                last_day = max(later)
        horizon = trading_days_between(last_day, p1)
        samples = simulate_level(obs, level, horizon, series.log, rng)
        info = f"{series.a} at {level:.3f} on {last_day}{note}; {horizon} trading days to {p1}"
        values = list(np.quantile(samples, PERCENTILES))
    elif series.kind == "vix_max":
        hist = [r for r in cboe_vix() if r[0] <= _completed_session_cutoff(now)]
        last_day = hist[-1][0]
        gap = trading_days_between(last_day, p0)
        v0, values = vix_max_quantiles(hist, gap, days, PERCENTILES)
        info = (f"VIX closed at {v0:.2f} on {last_day}; highest intraday value over the {days} trading days "
                f"after {p0}, from Cboe history since 1990 weighted toward days near today's level")
    else:
        raise ValueError(series.kind)

    values = list(np.maximum.accumulate(values))
    pct = list(zip(PERCENTILES, (float(v) for v in values)))
    shown = ", ".join(f"P{round(p * 100)}={v:.3f}" for p, v in pct if p in (0.05, 0.25, 0.5, 0.75, 0.95))
    summary = (
        "Market Pulse quantitative forecast (no LLM). Market prices move close to a random walk, so the "
        "forecast is the distribution of outcomes implied by each series' recent volatility and its own "
        f"history.\n{info}.\n{shown}"
    )
    return MarketForecast(percentiles=pct, summary=summary)


def metaculus_cdf(percentiles: list[tuple[float, float]], lower: float, upper: float, size: int,
                  open_lower: bool, open_upper: bool) -> list[float]:
    """The forecast as the CDF Metaculus takes, on `size` evenly spaced points from lower to upper
    (linear scale), standardised as Metaculus documents: a uniform share so every bin gets at least
    max(0.01/(size-1), 5e-5), and 0.001 outside each open bound. (forecasting_tools mixes in only
    0.01, then its own check asks every step for 5e-5, so it rejects forecasts on questions with
    more than 200 bins.)"""
    ps = np.array([p for p, _ in percentiles])
    vs = np.array([v for _, v in percentiles]) + np.arange(len(percentiles)) * 1e-9 * (upper - lower)
    x = lower + (upper - lower) * np.arange(size) / (size - 1)
    f = np.interp(x, vs, ps)
    lo_slope = (ps[1] - ps[0]) / (vs[1] - vs[0])
    hi_slope = (ps[-1] - ps[-2]) / (vs[-1] - vs[-2])
    f = np.where(x < vs[0], np.maximum(0.0, ps[0] - lo_slope * (vs[0] - x)), f)
    f = np.where(x > vs[-1], np.minimum(1.0, ps[-1] + hi_slope * (x - vs[-1])), f)
    lo_to = 0.0 if open_lower else f[0]
    hi_to = 1.0 if open_upper else f[-1]
    if hi_to - lo_to < 1e-6:
        raise ValueError("no forecast mass inside the closed bounds")
    r = np.clip((f - lo_to) / (hi_to - lo_to), 0, 1)
    min_step = max(0.01 / (size - 1), 5e-5)
    cap = 0.2 * 200 / (size - 1)
    # a uniform share gives every bin its minimum (1% margin for rounding)
    uniform = 1.01 * min_step * (size - 1)
    scale = 1 - uniform - 0.001 * open_lower - 0.001 * open_upper
    cdf = scale * r + uniform * np.arange(size) / (size - 1) + 0.001 * open_lower
    # a forecast too concentrated for the per-bin cap: clip the tallest bins and spread the excess
    # over the others, proportionally to their mass, keeping the mass outside the bounds
    pmf = np.diff(cdf)
    for _ in range(100):
        over = pmf > cap
        if not over.any():
            break
        excess = (pmf[over] - cap * 0.999).sum()
        pmf[over] = cap * 0.999
        pmf[~over] += excess * pmf[~over] / pmf[~over].sum()
    cdf = np.round(np.concatenate([[cdf[0]], cdf[0] + np.cumsum(pmf)]), 10)
    steps = np.diff(cdf)
    if not np.all(np.isfinite(cdf)) or steps.min() < min_step or steps.max() > cap:
        raise ValueError(f"CDF out of Metaculus limits: step {steps.min():.2e}..{steps.max():.3f}")
    return [round(float(c), 10) for c in cdf]


def is_due(already_forecasted: bool, last_forecast: datetime | None, close_time: datetime, now: datetime) -> bool:
    """Forecast at first sight, then once more inside the last REFRESH_HOURS before close."""
    if now >= close_time:
        return False
    if not already_forecasted:
        return True
    if last_forecast is None:  # forecast but no timestamp: never risk posting on every run
        return False
    window = close_time - timedelta(hours=REFRESH_HOURS)
    return now >= window and last_forecast < window


def run(client, publish: bool, tournament: str, now: datetime | None = None) -> tuple[int, list]:
    """Forecast every due market question of `tournament`. Returns (posted, unmatched questions);
    the caller sends the unmatched, not yet forecast questions through the LLM pipeline."""
    now = now or datetime.now(timezone.utc)
    posted, unmatched = 0, []
    for q in client.get_all_open_questions_from_tournament(tournament):
        series = match_series(q.question_text)
        if series is None or not hasattr(q, "upper_bound"):
            if not q.already_forecasted:
                unmatched.append(q)
            continue
        close = q.close_time
        if close.tzinfo is None:
            close = close.replace(tzinfo=timezone.utc)
        label = (q.api_json.get("question") or {}).get("label") or q.question_text
        try:
            last = q.timestamp_of_my_last_forecast
            if not is_due(bool(q.already_forecasted), last, close, now):
                continue
            if q.zero_point is not None:
                raise ValueError("log-scaled question")
            fc = forecast_market_question(series, label, close, now, seed=q.id_of_question)
            cdf = metaculus_cdf(fc.percentiles, q.lower_bound, q.upper_bound, q.cdf_size,
                                q.open_lower_bound, q.open_upper_bound)
        except Exception:
            logger.exception(f"Market Pulse: no forecast for {q.page_url} ({label})")
            continue
        print(f"Market Pulse {q.page_url} [{label}] {'posting' if publish else 'dry run'}:\n{fc.summary}")
        if not publish:
            continue
        if datetime.now(timezone.utc) >= close:
            logger.warning(f"Market Pulse: {q.page_url} closed before posting")
            continue
        try:
            client.post_numeric_question_prediction(q.id_of_question, cdf)
            posted += 1
        except Exception:
            logger.exception(f"Market Pulse: posting failed for {q.page_url} ({label})")
            continue
        for attempt in range(3):
            if datetime.now(timezone.utc) >= close:
                break
            try:
                client.post_question_comment(q.id_of_post, f"{label}\n\n{fc.summary}")
                break
            except Exception:
                if attempt == 2:
                    logger.exception(f"Market Pulse: comment failed for {q.page_url} ({label})")
                else:
                    time.sleep(2 ** (attempt + 1))
    return posted, unmatched
