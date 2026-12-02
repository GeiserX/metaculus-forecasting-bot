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
    late = close - timedelta(hours=mp.REFRESH_HOURS - 1)
    assert mp.is_due(False, None, close, early)
    assert not mp.is_due(True, early, close, early + timedelta(hours=1))
    assert mp.is_due(True, early, close, late)
    assert not mp.is_due(True, late, close, late + timedelta(minutes=20))
    assert not mp.is_due(False, None, close, close + timedelta(minutes=1))
    # forecast already there but its time unknown: do not post again on every run
    assert not mp.is_due(True, None, close, late)


def test_friday_close_refreshes_after_thursday_close():
    close = datetime(2026, 12, 18, 4, tzinfo=UTC)  # gold "Dec 18 - Jan 1"
    window = close - timedelta(hours=mp.REFRESH_HOURS)
    assert mp._completed_session_cutoff(window) == date(2026, 12, 17)


def test_contract_rolls_match_yahoo_switch_days():
    # observed: CL=F moved to CLF27 on 2026-11-23, ES=F to ESZ26 on 2026-09-21
    assert mp.contract_rolls("CL=F", date(2026, 11, 13), date(2026, 11, 27)) == [
        (date(2026, 11, 23), "CLZ26.NYM", "CLF27.NYM")]
    assert mp.contract_rolls("ES=F", date(2026, 9, 11), date(2026, 9, 25)) == [
        (date(2026, 9, 21), "ESU26.CME", "ESZ26.CME")]
    # the two remaining 26Q4 periods
    assert mp.contract_rolls("ES=F", date(2026, 12, 4), date(2026, 12, 18)) == []
    assert mp.contract_rolls("ES=F", date(2026, 12, 18), date(2026, 12, 31)) == [
        (date(2026, 12, 21), "ESZ26.CME", "ESH27.CME")]
    assert mp.contract_rolls("CL=F", date(2026, 12, 18), date(2026, 12, 31)) == [
        (date(2026, 12, 22), "CLF27.NYM", "CLG27.NYM")]
    assert mp.contract_rolls("GC=F", date(2026, 12, 18), date(2026, 12, 31)) == []
    assert mp.contract_rolls("NVDA", date(2026, 12, 18), date(2026, 12, 31)) == []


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


@pytest.mark.parametrize("cdf_size, lo, hi, centre, spread", [
    (201, -5.0, 5.0, 0.0, 1.5),
    (302, 1.745, 4.755, 3.5, 0.15),
    (302, 1.745, 4.755, 4.9, 0.10),  # mass mostly above the range: the 2025-04-07 replay
    (201, 4.255, 6.255, 4.0, 0.05),
])
def test_metaculus_cdf_is_valid(cdf_size, lo, hi, centre, spread):
    pct = [(p, centre + spread * float(np.tan(np.pi * (p - 0.5))) / 3) for p in mp.PERCENTILES]
    cdf = mp.metaculus_cdf(pct, lo, hi, cdf_size, True, True)
    steps = np.diff(cdf)
    assert len(cdf) == cdf_size
    assert steps.min() >= max(0.01 / (cdf_size - 1), 5e-5) - 1e-9
    assert steps.max() <= 0.2 * 200 / (cdf_size - 1)
    assert cdf[0] >= 0.001 and cdf[-1] <= 0.999
    mid = int(np.searchsorted(cdf, 0.5))
    if lo < centre < hi:
        assert abs(lo + (hi - lo) * mid / (cdf_size - 1) - centre) < (hi - lo) / 20


class _Q:
    def __init__(self, qid, forecasted=False, last=None):
        self.question_text = "What will be the ending value of the UST 10Y Yield for these biweekly periods of Q4 2026?"
        self.id_of_question = self.id_of_post = qid
        self.page_url = f"q{qid}"
        self.already_forecasted, self.timestamp_of_my_last_forecast = forecasted, last
        self.close_time = datetime(2099, 1, 4, 4, tzinfo=UTC)
        self.api_json = {"question": {"label": "Jan 4 - Jan 15"}}
        self.lower_bound, self.upper_bound, self.cdf_size = 4.255, 6.255, 201
        self.open_lower_bound = self.open_upper_bound = True
        self.zero_point = None


class _Client:
    def __init__(self, questions, fail_on=()):
        self.questions, self.fail_on, self.posted, self.comments = questions, fail_on, [], []

    def get_all_open_questions_from_tournament(self, _):
        return self.questions

    def post_numeric_question_prediction(self, qid, cdf):
        if qid in self.fail_on:
            raise RuntimeError("server error")
        self.posted.append(qid)

    def post_question_comment(self, pid, text):
        self.comments.append(pid)


def test_run_keeps_going_after_a_failed_post(monkeypatch):
    fake = mp.MarketForecast(percentiles=[(p, 4.9 + 0.1 * float(np.tan(np.pi * (p - 0.5))) / 3) for p in mp.PERCENTILES],
                             summary="s")
    monkeypatch.setattr(mp, "forecast_market_question", lambda *a, **k: fake)
    client = _Client([_Q(1), _Q(2), _Q(3, forecasted=True, last=None)], fail_on=(1,))
    posted, unmatched = mp.run(client, True, "t", now=datetime(2098, 12, 30, tzinfo=UTC))
    assert (posted, client.posted, client.comments, unmatched) == (1, [2], [2], [])


def test_metaculus_cdf_edge_cases():
    # very narrow forecast on a 302-point grid: still fits the per-bin cap
    narrow = [(p, 3.0 + 0.0005 * float(np.tan(np.pi * (p - 0.5)))) for p in mp.PERCENTILES]
    cdf = mp.metaculus_cdf(narrow, 1.745, 4.755, 302, True, True)
    assert max(np.diff(cdf)) <= 0.2 * 200 / 301
    # all mass above a closed upper bound: refused, not NaN
    above = [(p, 10 + p) for p in mp.PERCENTILES]
    with pytest.raises(ValueError):
        mp.metaculus_cdf(above, 0.0, 1.0, 201, False, False)
    # few bins, flat tail: rounding keeps every step at the server minimum
    flat = [(p, 100 + p) for p in mp.PERCENTILES]
    cdf = mp.metaculus_cdf(flat, 0.0, 17.0, 19, True, True)
    assert min(np.diff(cdf)) >= 0.01 / 18
