from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from forecasting_tools import NumericDistribution, Percentile

import market_pulse as mp

UTC = timezone.utc


@pytest.mark.parametrize(
    "label, close, expected",
    [
        ("Dec 7 - Dec 18", datetime(2026, 12, 7, 4, tzinfo=UTC), (date(2026, 12, 7), date(2026, 12, 18))),
        ("Dec 21 - Jan 1", datetime(2026, 12, 21, 4, tzinfo=UTC), (date(2026, 12, 21), date(2027, 1, 1))),
        ("Nov 9-20 (wider range)", datetime(2026, 11, 9, 4, tzinfo=UTC), (date(2026, 11, 9), date(2026, 11, 20))),
        ("Dec 7 - Dec 18 (wider range)", datetime(2026, 12, 7, 4, tzinfo=UTC), (date(2026, 12, 7), date(2026, 12, 18))),
        ("Dec 18 - Jan 1", datetime(2026, 12, 18, 4, tzinfo=UTC), (date(2026, 12, 18), date(2027, 1, 1))),
        ("Jan 4 - Jan 15", datetime(2027, 1, 4, 4, tzinfo=UTC), (date(2027, 1, 4), date(2027, 1, 15))),
    ],
)
def test_parse_period(label, close, expected):
    assert mp.parse_period(label, close) == expected


def test_trading_days_skip_weekends_and_holidays():
    # Dec 18 2026 close to Dec 31: Dec 21-24, 28-31 (Dec 25 is a holiday)
    assert mp.trading_days_between(date(2026, 12, 18), date(2026, 12, 31)) == 8
    assert mp.trading_days_between(date(2026, 12, 4), date(2026, 12, 18)) == 10
    assert mp.last_trading_day_on_or_before(date(2027, 1, 1)) == date(2026, 12, 31)
    assert mp.last_trading_day_on_or_before(date(2026, 12, 6)) == date(2026, 12, 4)


@pytest.mark.parametrize(
    "text, kind",
    [
        ("What will be the maximum intraday value of the VIX over these biweekly periods in Q4 2026? (Dec 7 - Dec 18)", "vix_max"),
        ("What will be the ending value of the UST 10Y Yield for these biweekly periods of Q4 2026? (Dec 7 - Dec 18)", "level"),
        ("What will be the ending value of the ICE BofA US High Yield Option-Adjusted Spread for these biweekly periods of Q4 2026?", "level"),
        ("How much will Nvidia's stock price returns exceed Microsoft's in these biweekly periods of Q4 2026?", "spread"),
        ("How much will Nvidia's stock price returns exceed Apple's in these biweekly periods of Q4 2026?", "spread"),
        ("How much will Nasdaq-100 Futures total price returns exceed S&P 500 Futures in these biweekly periods?", "spread"),
        ("How much will Gold Futures total price returns exceed S&P 500 Futures in these biweekly periods?", "spread"),
        ("How much will Crude Oil Futures total price returns exceed S&P 500 Futures in these biweekly periods?", "spread"),
    ],
)
def test_match_series(text, kind):
    assert mp.match_series(text).kind == kind


def test_unknown_question_is_left_to_the_llm():
    assert mp.match_series("What will Nvidia's next quarterly revenue be?") is None


def test_is_due_first_sight_then_once_in_the_last_window():
    close = datetime(2026, 12, 7, 4, tzinfo=UTC)
    early = close - timedelta(hours=100)
    late = close - timedelta(hours=10)
    assert mp.is_due(False, None, close, early)
    assert not mp.is_due(True, early, close, early + timedelta(hours=1))
    assert mp.is_due(True, early, close, late)
    assert not mp.is_due(True, late, close, late + timedelta(hours=1))
    assert not mp.is_due(False, None, close, close + timedelta(minutes=1))


def _random_walk(n, vol, seed):
    rng = np.random.default_rng(seed)
    start = date(2022, 1, 3)
    days = [start + timedelta(days=i) for i in range(n)]
    return days, 100 * np.exp(np.cumsum(rng.standard_t(5, n) * vol / np.sqrt(5 / 3)))


def test_spread_width_matches_volatility():
    days, a = _random_walk(1000, 0.02, 1)
    _, b = _random_walk(1000, 0.01, 2)
    s = mp.simulate_spread(dict(zip(days, a)), dict(zip(days, b)), 10, np.random.default_rng(0))
    expected_sd = 100 * np.sqrt(10 * (0.02**2 + 0.01**2))
    assert abs(np.median(s)) < 0.5
    assert 0.7 * expected_sd < s.std() < 1.3 * expected_sd


def test_level_and_vix_quantiles_are_ordered_and_sane():
    days, x = _random_walk(1000, 0.01, 3)
    obs = dict(zip(days, x / 25))  # around 4
    s = mp.simulate_level(obs, 4.9, 10, False, np.random.default_rng(0))
    q = np.quantile(s, mp.PERCENTILES)
    assert np.all(np.diff(q) >= 0) and q[0] < 4.9 < q[-1]

    hist = [(d, v * 1.05, v) for d, v in zip(days, x / 5)]
    v0, vq = mp.vix_max_quantiles(hist, 0, 10, mp.PERCENTILES)
    assert np.all(np.diff(vq) >= 0)
    assert vq[len(vq) // 2] > v0  # the maximum of the next ten highs sits above today's close


@pytest.mark.parametrize("cdf_size, lo, hi", [(201, -5.0, 5.0), (302, 1.745, 4.755)])
def test_percentiles_make_a_valid_metaculus_cdf(cdf_size, lo, hi):
    mid = (lo + hi) / 2
    pct = [Percentile(percentile=p, value=mid + (hi - lo) * 0.1 * np.tan(np.pi * (p - 0.5)) / 6) for p in mp.PERCENTILES]
    dist = NumericDistribution(
        declared_percentiles=pct, open_upper_bound=True, open_lower_bound=True,
        upper_bound=hi, lower_bound=lo, zero_point=None, cdf_size=cdf_size,
    )
    cdf = [p.percentile for p in dist.get_cdf()]
    assert len(cdf) == cdf_size
    assert all(b >= a for a, b in zip(cdf, cdf[1:]))
    assert 0 < cdf[0] < 0.05 and 0.95 < cdf[-1] < 1
