"""Tests for the calculations in analytics.py.  Run with:  pytest"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analytics as an  # noqa: E402


def prices_from_returns(returns: dict[str, list[float]], start="2020-01-01") -> pd.DataFrame:
    n = len(next(iter(returns.values()))) + 1
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame(
        {k: 100 * np.cumprod([1.0, *(1 + np.array(v))]) for k, v in returns.items()}, index=idx
    )


def random_prices(n=800, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    rets = rng.multivariate_normal(
        [0.0004, 0.0003, 0.0001],
        [[1e-4, 6e-5, -1e-5], [6e-5, 1.2e-4, 0], [-1e-5, 0, 2e-5]],
        size=n,
    )
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=["A", "B", "C"])


def test_metrics_known_values():
    p = pd.DataFrame(
        {"A": [100, 110, 99, 121]},
        index=pd.to_datetime(["2020-01-01", "2020-07-01", "2021-01-01", "2021-07-01"]),
    )
    m = an.compute_metrics(p).loc["A"]
    assert m["Total return"] == pytest.approx(0.21)
    assert m["Max drawdown"] == pytest.approx(-0.10)  # 110 -> 99
    years = (p.index[-1] - p.index[0]).days / 365.25
    assert m["Annualised return"] == pytest.approx(1.21 ** (1 / years) - 1)
    k = an.periods_per_year(p.index)
    avg = p["A"].pct_change().dropna().mean() * k
    assert m["Sharpe ratio"] == pytest.approx(avg / m["Annualised volatility"])


def test_normalise_starts_at_100():
    p = random_prices()
    assert (an.normalise(p).iloc[0] == 100).all()


def test_align_uses_common_dates_only():
    a = pd.Series(1.0, index=pd.bdate_range("2020-01-01", periods=100))
    b = pd.Series(2.0, index=pd.bdate_range("2020-03-02", periods=100))
    df = an.align_common_period({"A": a, "B": b}, "Max")
    assert df.index[0] == pd.Timestamp("2020-03-02")
    assert df.notna().all().all()


def test_align_rejects_too_short_overlap():
    a = pd.Series(1.0, index=pd.bdate_range("2020-01-01", periods=30))
    b = pd.Series(1.0, index=pd.bdate_range("2020-02-05", periods=30))
    with pytest.raises(an.DataError):
        an.align_common_period({"A": a, "B": b}, "Max")


def test_buy_and_hold_matches_initial_weights_times_growth():
    p = random_prices()
    port = an.portfolio_value(p, [0.5, 0.3, 0.2], rebalance=None)
    growth = p.iloc[-1] / p.iloc[0]
    assert port.iloc[-1] == pytest.approx(100 * (0.5 * growth["A"] + 0.3 * growth["B"] + 0.2 * growth["C"]))


def test_rebalancing_resets_weights():
    # A doubles on Fri 31 Jan (a month end), then halves on Mon 3 Feb.
    p = prices_from_returns({"A": [1.0, -0.5], "B": [0.0, 0.0]}, start="2020-01-30")
    hold = an.portfolio_value(p, [0.5, 0.5], rebalance=None)
    monthly = an.portfolio_value(p, [0.5, 0.5], rebalance="M")
    assert hold.iloc[1] == monthly.iloc[1] == pytest.approx(150)  # A 50 -> 100, B 50
    # Buy & hold: A 100 -> 50, B 50 => 100
    assert hold.iloc[-1] == pytest.approx(100)
    # Monthly: reset to 75/75 at the 31 Jan close, then A 75 -> 37.5 => 112.5
    assert monthly.iloc[-1] == pytest.approx(112.5)


def test_rebalancing_differs_from_buy_and_hold():
    p = random_prices()
    hold = an.portfolio_value(p, [0.5, 0.5, 0.0], None)
    monthly = an.portfolio_value(p, [0.5, 0.5, 0.0], "M")
    assert hold.iloc[0] == monthly.iloc[0] == 100
    assert hold.iloc[-1] != pytest.approx(monthly.iloc[-1])


def test_weights_are_rescaled():
    p = random_prices()
    assert an.portfolio_value(p, [2, 2, 0]).equals(an.portfolio_value(p, [0.5, 0.5, 0]))


def test_efficient_frontier_properties():
    p = random_prices()
    f = an.efficient_frontier(p)
    for w in (f.presets["Min volatility"], f.presets[an.TANGENCY]):
        assert w.sum() == pytest.approx(1)
        assert (w >= -1e-9).all()
    min_ret, min_vol = f.stats(f.presets["Min volatility"])
    # The min-volatility mix is no riskier than any single ETF or any frontier point
    assert min_vol <= f.assets["Volatility"].min() + 1e-9
    assert min_vol <= f.curve["Volatility"].min() + 1e-6
    # The max-Sharpe mix beats every single ETF and the min-vol mix on return per unit of risk
    s_ret, s_vol = f.stats(f.presets[an.TANGENCY])
    assert s_ret / s_vol >= (f.assets["Return"] / f.assets["Volatility"]).max() - 1e-6
    assert s_ret / s_vol >= min_ret / min_vol - 1e-6
    # Frontier: return rises with volatility
    assert f.curve["Return"].is_monotonic_increasing


def test_convert_currency_carries_rate_over_holidays():
    prices = pd.Series([10.0, 10.0, 10.0], index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]))
    fx = pd.Series([2.0, 3.0], index=pd.to_datetime(["2024-01-01", "2024-01-03"]))
    out = an.convert_currency(prices, fx)
    assert out.tolist() == [20.0, 20.0, 30.0]


def test_sharpe_uses_risk_free_rate():
    p = random_prices()
    m0 = an.compute_metrics(p, rf=0.0)
    m4 = an.compute_metrics(p, rf=0.04)
    expected = m0["Sharpe ratio"] - 0.04 / m0["Annualised volatility"]
    assert np.allclose(m4["Sharpe ratio"], expected)


def test_average_rate_carries_last_value_forward():
    rates = pd.Series([0.01, 0.03], index=pd.to_datetime(["2020-01-01", "2020-01-03"]))
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    assert an.average_rate(rates, idx) == pytest.approx((0.01 + 0.03 + 0.03) / 3)
    assert an.average_rate(None, idx) == 0.0


def test_risk_parity_equalises_risk_contributions():
    _, cov = an.annualised_inputs(random_prices())
    w = an.risk_parity_weights(cov)
    assert w.sum() == pytest.approx(1)
    assert np.allclose(an.risk_contributions(w, cov), 1 / len(w), atol=1e-4)


def test_max_diversification_beats_other_mixes():
    _, cov = an.annualised_inputs(random_prices())
    vols = np.sqrt(np.diag(cov))

    def ratio(w):
        return (w @ vols) / np.sqrt(w @ cov @ w)

    best = ratio(an.max_diversification_weights(cov))
    for w in (np.full(3, 1 / 3), an.min_volatility_weights(cov), an.risk_parity_weights(cov)):
        assert best >= ratio(w) - 1e-6


def test_max_sharpe_with_risk_free_rate():
    p = random_prices()
    f = an.efficient_frontier(p, rf=0.02)
    ret, vol = f.stats(f.presets[an.TANGENCY])
    best_single = ((f.assets["Return"] - 0.02) / f.assets["Volatility"]).max()
    assert (ret - 0.02) / vol >= best_single - 1e-6
    # Weights along the frontier are valid portfolios
    assert np.allclose(f.curve_weights.sum(axis=1), 1)
    assert len(f.curve_weights) == len(f.curve)


def test_out_of_sample_uses_only_first_half_for_weights():
    p = random_prices()
    oos = an.out_of_sample_test(p, None, "Q")
    assert oos.train.index[-1] == oos.test.index[0] == oos.split_date
    # Weights depend only on the first half: changing the second half changes nothing
    p2 = p.copy()
    p2.iloc[len(p) // 2 + 1:] *= 1.5
    oos2 = an.out_of_sample_test(p2, None, "Q")
    assert np.allclose(oos.weights, oos2.weights)
    assert np.allclose(oos.values.iloc[0], 100)
    assert list(oos.summary.index) == an.STRATEGIES


def test_cash_index_grows_at_the_risk_free_rate():
    idx = pd.date_range("2020-01-01", periods=366, freq="D")
    cash = an.cash_index(pd.Series(0.05, index=[idx[0]]), idx)
    assert cash.iloc[0] == 100
    assert cash.iloc[-1] == pytest.approx(105.1, abs=0.1)  # 5% a year, accrued daily
    assert (an.cash_index(None, idx) == 100).all()


def test_data_quality_flags_implausible_holdings():
    p = random_prices()
    p.loc[p.index[100]:, "B"] *= 3  # a +200% one-day jump
    warnings = an.data_quality_warnings(p, {"A": "ETF", "B": "ETF", "C": "EQUITY"})
    assert len(warnings) == 2
    assert "**B**" in warnings[0] and "one-day move" in warnings[0]
    assert "**C**" in warnings[1] and "not an ETF" in warnings[1]
    assert an.data_quality_warnings(random_prices()) == []


def _returns_to_prices(**rets) -> pd.DataFrame:
    return prices_from_returns({k: list(v) for k, v in rets.items()})


def test_benchmark_stats_exact_leverage():
    b = np.random.default_rng(1).normal(0.0005, 0.01, 500)
    p = _returns_to_prices(B=b, X=2 * b)  # X always moves twice as much as the benchmark
    s = an.benchmark_stats(p[["X"]], p["B"], None).loc["X"]
    k = an.periods_per_year(p.index)
    assert s["Beta"] == pytest.approx(2.0)
    assert s["R²"] == pytest.approx(1.0) and s["Correlation"] == pytest.approx(1.0)
    assert s["Up capture"] == pytest.approx(2.0) and s["Down capture"] == pytest.approx(2.0)
    assert s["Alpha (ann.)"] == pytest.approx(0.0, abs=1e-9)
    assert s["Sharpe ratio"] == pytest.approx(an.compute_metrics(p).loc["X", "Sharpe ratio"])


def test_benchmark_stats_constant_alpha():
    b = np.random.default_rng(2).normal(0.0004, 0.01, 800)
    p = _returns_to_prices(B=b, X=b + 0.0002)  # beats the benchmark by 2bp every day
    s = an.benchmark_stats(p[["X"]], p["B"], None).loc["X"]
    assert s["Beta"] == pytest.approx(1.0)
    assert s["Alpha (ann.)"] == pytest.approx(0.0002 * an.periods_per_year(p.index), rel=1e-4)


def test_benchmark_stats_use_the_risk_free_rate():
    idx = pd.bdate_range("2020-01-01", periods=501)
    rf_d = 0.05 / an.periods_per_year(idx)
    b = np.random.default_rng(3).normal(0.0004, 0.01, 500)
    x = rf_d + 1.2 * (b - rf_d)  # exactly beta 1.2 and zero alpha *after* subtracting cash
    p = _returns_to_prices(B=b, X=x)
    rates = pd.Series(0.05, index=[idx[0]])
    s = an.benchmark_stats(p[["X"]], p["B"], rates).loc["X"]
    assert s["Beta"] == pytest.approx(1.2)
    assert s["Alpha (ann.)"] == pytest.approx(0.0, abs=1e-8)


def test_benchmark_stats_edge_cases():
    rng = np.random.default_rng(4)
    b, noise = rng.normal(0.0004, 0.01, 800), rng.normal(0.0004, 0.01, 800)
    p = _returns_to_prices(B=b, N=noise, I=-b)
    s = an.benchmark_stats(p[["N", "I"]], p["B"], None)
    assert abs(s.loc["N", "Alpha t-stat"]) < 4  # pure noise has no significant alpha
    assert s.loc["N", "R²"] < 0.05
    assert s.loc["I", "Beta"] == pytest.approx(-1.0)


def test_sharpe_is_consistent_with_the_optimiser():
    # The Sharpe ratio in the tables must equal the one the Max Sharpe optimiser maximises.
    p = random_prices()
    rf = 0.02
    m = an.compute_metrics(p, rf)
    f = an.efficient_frontier(p, rf)
    opt = (f.assets["Return"] - rf) / f.assets["Volatility"]
    assert np.allclose(m["Sharpe ratio"], opt)
    best = an.compute_metrics(
        pd.DataFrame({"T": an.portfolio_value(p, f.presets[an.TANGENCY], "M")}), rf
    )["Sharpe ratio"].iloc[0]
    assert best >= m["Sharpe ratio"].max() - 0.05  # monthly rebalancing, so not exact


def test_limits_feasibility():
    assert an.limits_feasible(3, (0.0, 1.0))
    assert an.limits_feasible(4, (0.05, 0.30))
    assert not an.limits_feasible(3, (0.0, 0.30))  # 3 x 30% < 100%
    assert not an.limits_feasible(10, (0.15, 1.0))  # 10 x 15% > 100%


def test_weight_limits_are_respected_everywhere():
    p = random_prices()
    limits = (0.10, 0.45)
    f = an.efficient_frontier(p, rf=0.01, limits=limits)
    for name in ["Min volatility", an.TANGENCY, "Max diversification"]:
        w = f.presets[name]
        assert w.min() >= limits[0] - 1e-6 and w.max() <= limits[1] + 1e-6, name
    assert (f.curve_weights.to_numpy() >= limits[0] - 1e-6).all()
    assert (f.curve_weights.to_numpy() <= limits[1] + 1e-6).all()
    # With no lower limit, min volatility puts (almost) nothing in the riskiest asset;
    # with a 10% floor, every holding gets at least 10%.
    free = an.efficient_frontier(p, rf=0.01)
    assert free.presets["Min volatility"].min() < 0.10
    oos = an.out_of_sample_test(p, None, "Q", limits=limits)
    opt = oos.weights[["Min volatility", an.TANGENCY, "Max diversification"]].to_numpy()
    assert (opt >= limits[0] - 1e-6).all() and (opt <= limits[1] + 1e-6).all()


def test_capm_expected_returns():
    idx = pd.bdate_range("2020-01-01", periods=501)
    rf_d = 0.03 / an.periods_per_year(idx)
    rng = np.random.default_rng(7)
    b = rng.normal(0.0004, 0.01, 500)
    p = _returns_to_prices(B=b, X=rf_d + 1.2 * (b - rf_d), Y=rf_d + 0.5 * (b - rf_d))
    rates = pd.Series(0.03, index=[idx[0]])
    mu = an.capm_expected_returns(p[["X", "Y"]], p["B"], rates, 0.05)
    assert mu[0] == pytest.approx(0.03 + 1.2 * 0.05)
    assert mu[1] == pytest.approx(0.03 + 0.5 * 0.05)


def test_frontier_uses_supplied_expected_returns():
    p = random_prices()
    mu = np.array([0.08, 0.06, 0.03])
    f = an.efficient_frontier(p, rf=0.02, mu=mu)
    assert np.allclose(f.assets["Return"], mu)
    assert f.curve["Return"].max() == pytest.approx(0.08, abs=1e-4)


# ---- Finding European listings ------------------------------------------------
def _fake_market(listings: dict[str, str]):
    """listings: symbol -> instrument type. Returns (fetch, calls) where fetch mimics fetch_ticker."""
    calls = []

    def fetch(sym):
        calls.append(sym)
        if sym not in listings:
            raise an.DataError(f"No price data found for '{sym}'.")
        return an.TickerData(sym, pd.Series([1.0]), "EUR", listings[sym])

    return fetch, calls


def _no_search(q):
    raise AssertionError("search should not be called")


def test_resolve_us_etf_unchanged():
    fetch, _ = _fake_market({"SPY": "ETF"})
    assert an.resolve_ticker("spy", ".DE", fetch, _no_search) == ("SPY", None)


def test_resolve_bare_european_ticker_gets_suffix():
    fetch, _ = _fake_market({"VWCE.DE": "ETF", "VWCE.MI": "ETF"})
    sym, note = an.resolve_ticker("VWCE", ".DE", fetch, _no_search)
    assert sym == "VWCE.DE" and "Xetra" in note
    # preferred exchange wins when the ETF is listed on several
    assert an.resolve_ticker("VWCE", ".MI", fetch, _no_search)[0] == "VWCE.MI"


def test_resolve_prefers_european_etf_over_us_non_etf():
    fetch, _ = _fake_market({"IWDA": "EQUITY", "IWDA.AS": "ETF"})
    assert an.resolve_ticker("IWDA", ".DE", fetch, _no_search)[0] == "IWDA.AS"


def test_resolve_keeps_symbol_with_suffix_without_lookups():
    fetch, calls = _fake_market({})
    assert an.resolve_ticker("cspx.l", ".DE", fetch, _no_search) == ("CSPX.L", None)
    assert calls == []


def test_resolve_isin_picks_preferred_exchange():
    results = pd.DataFrame({
        "Symbol": ["VWRA.L", "VWCE.DE", "VWCE.MI", "VWCE.F"],
        "Name": ["Vanguard FTSE All-World"] * 4,
        "Exchange": ["London", "XETRA", "Milan", "Frankfurt"],
        "Type": ["ETF", "ETF", "ETF", "ETF"],
    })
    search = lambda q: results  # noqa: E731
    sym, note = an.resolve_ticker("IE00BK5BQT80", ".MI", None, search)
    assert sym == "VWCE.MI" and note.startswith("IE00BK5BQT80 → VWCE.MI")
    assert an.resolve_ticker("IE00BK5BQT80", ".SW", None, search)[0] == "VWCE.DE"  # next in order


def test_resolve_not_found_and_rate_limits():
    fetch, _ = _fake_market({})
    with pytest.raises(an.DataError, match="wasn't found"):
        an.resolve_ticker("NOPE", ".DE", fetch, _no_search)

    def limited(sym):
        raise an.RateLimitError("slow down")

    with pytest.raises(an.RateLimitError):
        an.resolve_ticker("VWCE", ".DE", limited, _no_search)
    with pytest.raises(an.DataError, match="No Yahoo Finance listing"):
        an.resolve_ticker("IE00BK5BQT80", ".DE", None, lambda q: pd.DataFrame(columns=["Symbol", "Type"]))


# ---- Cash-rate downloads (network replaced by fakes) ------------------------
class _FakeResponse:
    def __init__(self, text, status=200):
        self.text, self.status = text, status

    def raise_for_status(self):
        if self.status != 200:
            raise RuntimeError(f"HTTP {self.status}")


def _fake_get(pages):
    """pages: URL fragment -> CSV text, or an int HTTP status for a failure."""
    def get(url, **kwargs):
        for frag, page in pages.items():
            if frag in url:
                return _FakeResponse("", page) if isinstance(page, int) else _FakeResponse(page)
        return _FakeResponse("", 404)
    return get


ESTR_CSV = "KEY,FREQ,TIME_PERIOD,OBS_VALUE\nEST.B,B,2019-10-01,-0.549\nEST.B,B,2024-01-02,3.90\n"
DFR_CSV = "KEY,FREQ,TIME_PERIOD,OBS_VALUE\nFM.D,D,2015-01-01,-0.20\nFM.D,D,2019-09-18,-0.50\nFM.D,D,2024-01-02,4.00\n"


def test_euro_rate_uses_estr_with_deposit_rate_before(monkeypatch):
    monkeypatch.setattr(an.requests, "get", _fake_get({"/EST/": ESTR_CSV, "/FM/": DFR_CSV}))
    rf = an.fetch_risk_free("EUR")
    assert "€STR" in rf.source
    assert rf.rates.index[0] == pd.Timestamp("2015-01-01")  # deposit rate fills the early years
    assert rf.rates[pd.Timestamp("2024-01-02")] == pytest.approx(0.039)  # €STR wins once it exists
    assert pd.Timestamp("2019-10-01") in rf.rates.index


def test_euro_rate_falls_back_to_fred_and_reports_reasons(monkeypatch):
    fred = "observation_date,ECBDFR\n2020-01-01,-0.5\n2024-01-01,4.0\n"
    monkeypatch.setattr(an.requests, "get", _fake_get({"/EST/": 503, "/FM/": 503, "fred": fred}))
    rf = an.fetch_risk_free("EUR")
    assert "FRED" in rf.source and rf.rates.iloc[-1] == pytest.approx(0.04)

    monkeypatch.setattr(an.requests, "get", _fake_get({}))  # everything down
    with pytest.raises(an.DataError) as err:
        an.fetch_risk_free("EUR")
    assert "ECB" in str(err.value) and "FRED" in str(err.value)  # the reason names each source
