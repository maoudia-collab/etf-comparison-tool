"""Data loading and performance maths for the ETF Comparison Tool.

This module has no Streamlit code in it, so every calculation can be tested
on its own (see tests/test_analytics.py).
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from scipy.optimize import minimize

# Yahoo quotes some markets in minor units (e.g. London in pence, "GBp").
# Map: reported currency -> (major currency, divisor)
MINOR_UNITS = {
    "GBp": ("GBP", 100.0),
    "GBX": ("GBP", 100.0),
    "ZAc": ("ZAR", 100.0),
    "ILA": ("ILS", 100.0),
}

PERIOD_YEARS = {"1Y": 1, "3Y": 3, "5Y": 5, "Max": None}

# Rebalancing options -> pandas period code (None = buy and hold)
REBALANCE = {
    "None (buy & hold)": None,
    "Monthly": "M",
    "Quarterly": "Q",
    "Annually": "Y",
}

# Cash-rate series on FRED (Federal Reserve Bank of St. Louis), quoted in % per year.
FRED_RATES = {
    "USD": ("DTB3", "US 3-month Treasury bill"),
    "EUR": ("ECBDFR", "ECB deposit facility rate"),
    "GBP": ("IUDSOIA", "SONIA, Bank of England"),
    "CHF": ("IRSTCI01CHM156N", "Swiss call money rate, OECD"),
    "CAD": ("IRSTCI01CAM156N", "Canadian call money rate, OECD"),
    "AUD": ("IRSTCI01AUM156N", "Australian call money rate, OECD"),
    "JPY": ("IRSTCI01JPM156N", "Japanese call money rate, OECD"),
}


class DataError(Exception):
    """A user-facing data problem (bad ticker, no data, ...)."""


class RateLimitError(DataError):
    """Yahoo Finance is temporarily refusing requests."""


@dataclass
class TickerData:
    ticker: str
    prices: pd.Series  # adjusted close, in `currency`, daily index without time zone
    currency: str  # major currency code, e.g. "USD"
    instrument_type: str | None = None  # Yahoo's label, e.g. "ETF" or "EQUITY"


@dataclass
class RiskFree:
    rates: pd.Series  # annual cash rate as a decimal (0.04 = 4%), dated
    source: str  # human-readable description of where it came from


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def _is_rate_limit(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return "ratelimit" in text or "rate limit" in text or "too many requests" in text


def _download_history(symbol: str, attempts: int = 3) -> tuple[pd.DataFrame, yf.Ticker]:
    """Full daily history for a Yahoo symbol, retrying if Yahoo rate-limits us."""
    for attempt in range(attempts):
        try:
            tk = yf.Ticker(symbol)
            return tk.history(period="max", auto_adjust=True), tk
        except Exception as exc:
            if not _is_rate_limit(exc):
                raise DataError(f"Could not download data for {symbol}: {exc}") from exc
            if attempt < attempts - 1:
                time.sleep(2 * 2**attempt)  # wait 2s, then 4s
    raise RateLimitError(
        "Yahoo Finance is temporarily limiting requests. Please wait a few minutes and try again."
    )


def _clean_index(s: pd.Series) -> pd.Series:
    """Drop gaps, remove time zones and keep one value per calendar day."""
    s = s.dropna()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_ticker(ticker: str) -> TickerData:
    """Full price history (split- and dividend-adjusted close) for one ticker."""
    hist, tk = _download_history(ticker)
    if hist is None or hist.empty or "Close" not in hist:
        raise DataError(f"No price data found for '{ticker}'. Check the ticker symbol.")

    prices = _clean_index(hist["Close"].astype(float))

    currency, instrument_type = None, None
    try:
        meta = tk.get_history_metadata()
        currency, instrument_type = meta.get("currency"), meta.get("instrumentType")
    except Exception:
        pass
    if not currency:
        try:
            currency = tk.fast_info.get("currency")
        except Exception:
            pass
    if not currency:
        raise DataError(f"Could not determine the trading currency of '{ticker}'.")

    if currency in MINOR_UNITS:
        currency, divisor = MINOR_UNITS[currency]
        prices = prices / divisor
    return TickerData(ticker, prices, currency.upper(), instrument_type)


def fetch_fx(src: str, dst: str) -> pd.Series:
    """Daily FX rate: how many units of `dst` one unit of `src` buys."""
    for pair, invert in ((f"{src}{dst}=X", False), (f"{dst}{src}=X", True)):
        try:
            hist, _ = _download_history(pair)
        except RateLimitError:
            raise
        except DataError:
            continue
        if hist is not None and not hist.empty:
            fx = _clean_index(hist["Close"].astype(float))
            return 1.0 / fx if invert else fx
    raise DataError(f"No exchange-rate data available for {src}→{dst}.")


def _fetch_fred(series_id: str) -> pd.Series:
    """Download one FRED series as a dated Series (values as published)."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
    except Exception as exc:
        raise DataError(f"Could not download {series_id} from FRED: {exc}") from exc
    df = pd.read_csv(io.StringIO(resp.text))
    s = pd.Series(
        pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(),  # missing values are "."
        index=pd.to_datetime(df.iloc[:, 0], errors="coerce"),
    )
    s = s[s.index.notna()].dropna()
    if s.empty:
        raise DataError(f"FRED series {series_id} returned no data.")
    return _clean_index(s)


def _fetch_ecb(flow: str, key: str) -> pd.Series:
    """Download one series from the ECB Data Portal (no API key needed)."""
    url = f"https://data-api.ecb.europa.eu/service/data/{flow}/{key}?format=csvdata"
    try:
        resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        s = pd.Series(
            pd.to_numeric(df["OBS_VALUE"], errors="coerce").to_numpy(),
            index=pd.to_datetime(df["TIME_PERIOD"], errors="coerce"),
        )
    except Exception as exc:
        raise DataError(f"Could not download {flow}.{key} from the ECB: {exc}") from exc
    s = s[s.index.notna()].dropna()
    if s.empty:
        raise DataError(f"The ECB series {flow}.{key} returned no data.")
    return _clean_index(s)


def _fetch_euro_rate() -> RiskFree:
    """Euro cash rate from the ECB: €STR since Oct 2019, the ECB deposit facility rate before."""
    errors = []
    try:
        estr = _fetch_ecb("EST", "B.EU000A2X2A25.WT")
    except DataError as exc:
        estr, errors = None, errors + [str(exc)]
    try:
        dfr = _fetch_ecb("FM", "D.U2.EUR.4F.KR.DFR.LEV")
    except DataError as exc:
        dfr, errors = None, errors + [str(exc)]
    if estr is not None and dfr is not None:
        rates = pd.concat([dfr[dfr.index < estr.index[0]], estr])
        return RiskFree(rates / 100, "€STR from the ECB, with the ECB deposit rate before Oct 2019")
    if estr is not None:
        return RiskFree(estr / 100, "€STR from the ECB")
    if dfr is not None:
        return RiskFree(dfr / 100, "ECB deposit facility rate from the ECB")
    raise DataError(" | ".join(errors))


def fetch_risk_free(currency: str) -> RiskFree:
    """Historical cash rate for a currency, as decimals (0.04 = 4% a year).

    EUR comes from the ECB itself, USD from Yahoo's T-bill yield; FRED is the source
    for other currencies and the fallback for EUR and USD.
    """
    problems = []
    if currency == "EUR":
        try:
            return _fetch_euro_rate()
        except DataError as exc:
            problems.append(str(exc))
    if currency == "USD":
        # Yahoo's 13-week T-bill yield (^IRX); FRED is the fallback.
        try:
            hist, _ = _download_history("^IRX")
            if hist is not None and not hist.empty:
                rates = _clean_index(hist["Close"].astype(float)) / 100
                return RiskFree(rates, "US 13-week Treasury bill (Yahoo ^IRX)")
        except DataError:
            pass
    if currency not in FRED_RATES:
        raise DataError(f"No cash-rate source is set up for {currency}.")
    series_id, label = FRED_RATES[currency]
    try:
        return RiskFree(_fetch_fred(series_id) / 100, f"{label} (FRED {series_id})")
    except DataError as exc:
        problems.append(str(exc))
        raise DataError(" | ".join(problems)) from exc


# --------------------------------------------------------------------------- #
# Finding European listings: exchange suffixes and ISINs
# --------------------------------------------------------------------------- #
# Yahoo lists European ETFs with an exchange suffix (VWCE.DE, SWDA.MI, IWDA.AS, CSPX.L ...).
EXCHANGES = {
    "Xetra (Germany)": ".DE",
    "Borsa Italiana (Milan)": ".MI",
    "Euronext Amsterdam": ".AS",
    "Euronext Paris": ".PA",
    "London Stock Exchange": ".L",
    "SIX Swiss Exchange": ".SW",
}
SUFFIX_NAMES = {v: k for k, v in EXCHANGES.items()}
ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


def search_listings(query: str, max_results: int = 15) -> pd.DataFrame:
    """Yahoo Finance search by name, ticker or ISIN: one row per listing."""
    try:
        quotes = yf.Search(query, max_results=max_results, news_count=0).quotes
    except Exception as exc:
        if _is_rate_limit(exc):
            raise RateLimitError(
                "Yahoo Finance is temporarily limiting requests. Please wait a few minutes and try again."
            ) from exc
        raise DataError(f"Yahoo Finance search failed: {exc}") from exc
    rows = [
        {
            "Symbol": str(q.get("symbol", "")).upper(),
            "Name": q.get("longname") or q.get("shortname") or "",
            "Exchange": q.get("exchDisp") or q.get("exchange") or "",
            "Type": str(q.get("quoteType", "")).upper(),
        }
        for q in quotes
        if q.get("symbol")
    ]
    return pd.DataFrame(rows, columns=["Symbol", "Name", "Exchange", "Type"])


def resolve_ticker(text: str, preferred_suffix: str, fetch, search) -> tuple[str, str | None]:
    """Turn what the user typed into a Yahoo symbol, plus a note if it was changed.

    - An ISIN (e.g. IE00BK5BQT80) is looked up with Yahoo's search; the ETF listing on the
      preferred exchange is chosen, else on the other European exchanges, else the first ETF.
    - A symbol with a suffix (VWCE.DE) or a special symbol (^IRX, EURUSD=X) is used as typed.
    - A bare symbol (VWCE) is tried in the US first; if it isn't found there, or isn't an ETF,
      the European exchanges are tried, preferred one first.
    `fetch(symbol)` returns TickerData or raises DataError; `search(query)` returns a
    DataFrame like `search_listings`.
    """
    t = text.strip().upper()
    order = [preferred_suffix] + [x for x in EXCHANGES.values() if x != preferred_suffix]

    def label(sym: str) -> str:
        suffix = "." + sym.rsplit(".", 1)[1] if "." in sym else ""
        return f" on {SUFFIX_NAMES[suffix]}" if suffix in SUFFIX_NAMES else ""

    if ISIN_RE.match(t):
        found = search(t)
        if found.empty:
            raise DataError(f"No Yahoo Finance listing found for ISIN {t}.")
        etfs = found[found["Type"] == "ETF"]
        pool = etfs if not etfs.empty else found
        symbol = pool.iloc[0]["Symbol"]
        for suffix in order:
            hit = pool[pool["Symbol"].str.endswith(suffix)]
            if not hit.empty:
                symbol = hit.iloc[0]["Symbol"]
                break
        return symbol, f"{t} → {symbol}{label(symbol)}"

    if "." in t or t.startswith("^") or "=" in t:
        return t, None

    def is_etf(td: TickerData) -> bool:
        return (td.instrument_type or "ETF").upper() == "ETF"

    us = None
    try:
        us = fetch(t)
        if is_etf(us):
            return t, None
    except RateLimitError:
        raise
    except DataError:
        pass
    for suffix in order:
        try:
            td = fetch(t + suffix)
        except RateLimitError:
            raise
        except DataError:
            continue
        if is_etf(td) or us is None:
            return t + suffix, f"{t} → {t + suffix}{label(t + suffix)}"
    if us is not None:
        return t, None  # only a non-ETF US listing exists; the data check will flag it
    raise DataError(
        f"'{t}' wasn't found on Yahoo Finance in the US or on the main European exchanges. "
        "Try the symbol with its exchange suffix (e.g. VWCE.DE), the fund's ISIN, or the "
        "**Find a ticker** search."
    )


def convert_currency(prices: pd.Series, fx: pd.Series) -> pd.Series:
    """Convert a price series using an FX series (carrying the last rate over holidays)."""
    union = fx.index.union(prices.index)
    rate = fx.reindex(union).ffill().reindex(prices.index)
    return (prices * rate).dropna()


def cash_index(rates: pd.Series | None, index: pd.DatetimeIndex, start_value: float = 100.0) -> pd.Series:
    """Value of cash earning the risk-free rate, on the given dates (starts at `start_value`)."""
    if rates is None or rates.empty:
        return pd.Series(start_value, index=index, name="Cash")
    daily = rates.reindex(rates.index.union(index)).ffill().bfill().reindex(index)
    years = index.to_series().diff().dt.days.fillna(0).to_numpy() / 365.25
    growth = np.cumprod(1 + daily.to_numpy() * years)  # simple interest between observations
    return pd.Series(start_value * growth, index=index, name="Cash")


def data_quality_warnings(
    prices: pd.DataFrame, instrument_types: dict[str, str | None] | None = None
) -> list[str]:
    """Plain-English warnings for holdings whose data looks implausible for an ETF."""
    instrument_types = instrument_types or {}
    rets = prices.pct_change().dropna()
    vols = rets.std() * np.sqrt(periods_per_year(prices.index))
    hints = {"TIPS": "TIP", "GOLD": "GLD", "BONDS": "AGG"}  # common mix-ups
    out = []
    for t in prices.columns:
        problems = []
        if vols[t] > 1.0:
            problems.append(f"annualised volatility of {vols[t]:.0%}")
        big = rets[t].abs().idxmax()
        if abs(rets[t][big]) > 0.4:
            problems.append(f"a one-day move of {rets[t][big]:+.0%} on {big:%d %b %Y}")
        kind = instrument_types.get(t)
        if kind and kind.upper() != "ETF":
            problems.append(f"Yahoo lists it as {kind.lower()}, not an ETF")
        if problems:
            hint = f" Did you mean **{hints[t]}**?" if t in hints else " Check the ticker symbol."
            out.append(f"**{t}** looks unusual: {', '.join(problems)}.{hint}")
    return out


def average_rate(rates: pd.Series | None, index: pd.DatetimeIndex) -> float:
    """Average annual cash rate over the dates in `index` (0 if no data)."""
    if rates is None or rates.empty:
        return 0.0
    daily = rates.reindex(rates.index.union(index)).ffill().reindex(index)
    return float(daily.mean()) if daily.notna().any() else 0.0


# --------------------------------------------------------------------------- #
# Alignment & metrics
# --------------------------------------------------------------------------- #
def align_common_period(
    series: dict[str, pd.Series], period: str, today: pd.Timestamp | None = None
) -> pd.DataFrame:
    """Put all series on the same trading days over the requested period.

    The window starts at the LATEST first-available date of any ETF (or the
    period start, if later), so every ETF is compared over identical dates.
    Only days on which every ETF has a price are kept.
    """
    if today is None:
        today = pd.Timestamp.today().normalize()
    df = pd.concat(series, axis=1).sort_index()

    years = PERIOD_YEARS[period]
    if years is not None:
        df = df.loc[df.index >= today - pd.DateOffset(years=years)]

    df = df.dropna(how="any")  # keep only days where every ETF traded
    if len(df) < 20:
        raise DataError(
            "Fewer than 20 shared trading days are available for these ETFs in the "
            "selected period. Try a longer period or different tickers."
        )
    return df


def periods_per_year(index: pd.DatetimeIndex) -> float:
    """Observations per year, estimated from the data itself (about 252 for daily data)."""
    span_years = (index[-1] - index[0]).days / 365.25
    return (len(index) - 1) / span_years


def compute_metrics(prices: pd.DataFrame, rf: float = 0.0) -> pd.DataFrame:
    """Total return, annualised return, annualised volatility, Sharpe ratio, max drawdown.

    rf: average annual risk-free (cash) rate over the period, as a decimal.
    The Sharpe ratio uses the standard ex-post definition: average annual return above cash
    (average daily return x periods per year, minus rf) divided by annualised volatility.
    This matches what the optimiser maximises, so "Max Sharpe" really has the highest Sharpe.
    """
    rets = prices.pct_change().dropna()
    span_years = (prices.index[-1] - prices.index[0]).days / 365.25
    ann_factor = periods_per_year(prices.index)

    total = prices.iloc[-1] / prices.iloc[0] - 1
    ann_ret = (1 + total) ** (1 / span_years) - 1  # compound annual growth rate
    ann_vol = rets.std(ddof=1) * np.sqrt(ann_factor)
    sharpe = (rets.mean() * ann_factor - rf) / ann_vol  # average excess return per unit of risk
    drawdown = prices / prices.cummax() - 1
    max_dd = drawdown.min()

    return pd.DataFrame(
        {
            "Total return": total,
            "Annualised return": ann_ret,
            "Annualised volatility": ann_vol,
            "Sharpe ratio": sharpe,
            "Max drawdown": max_dd,
        }
    )


def normalise(prices: pd.DataFrame, base: float = 100.0) -> pd.DataFrame:
    """Rescale every column so it starts at `base` (100 by default)."""
    return prices / prices.iloc[0] * base


def correlation(prices: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation of daily returns."""
    return prices.pct_change().dropna().corr()


# --------------------------------------------------------------------------- #
# Benchmark-relative (CAPM) analytics
# --------------------------------------------------------------------------- #
BENCH_COL = "__bench__"  # column name used for the benchmark inside combined tables


def daily_risk_free(rates: pd.Series | None, index: pd.DatetimeIndex) -> pd.Series:
    """Risk-free return per observation: the annual cash rate divided by periods per year."""
    if rates is None or rates.empty:
        return pd.Series(0.0, index=index)
    annual = rates.reindex(rates.index.union(index)).ffill().bfill().reindex(index)
    return annual / periods_per_year(index)


def excess_returns(prices: pd.DataFrame, rates: pd.Series | None) -> pd.DataFrame:
    """Daily returns minus the daily risk-free rate."""
    rets = prices.pct_change().dropna()
    return rets.sub(daily_risk_free(rates, prices.index).reindex(rets.index), axis=0)


def average_annual_return(prices: pd.DataFrame | pd.Series):
    """Arithmetic average daily return times periods per year (what the frontier uses)."""
    return prices.pct_change().dropna().mean() * periods_per_year(prices.index)


def benchmark_stats(
    prices: pd.DataFrame, bench: pd.Series, rates: pd.Series | None
) -> pd.DataFrame:
    """CAPM statistics of each column of `prices` against `bench`.

    Beta and alpha come from regressing daily excess returns on the benchmark's excess
    returns (the "characteristic line"). `prices` and `bench` must share the same dates.
    """
    allp = prices.assign(**{BENCH_COL: bench})
    rets = allp.pct_change().dropna()
    n, k = len(rets), periods_per_year(allp.index)
    rf = average_rate(rates, allp.index)
    base = compute_metrics(allp, rf)  # CAGR, volatility and Sharpe over the whole period
    ex = excess_returns(allp, rates)
    xb = ex[BENCH_COL]
    sxx = float(((xb - xb.mean()) ** 2).sum())
    rb = rets[BENCH_COL]
    up, down = rb > 0, rb < 0

    rows = {}
    for c in prices.columns:
        y = ex[c]
        beta = float(((xb - xb.mean()) * (y - y.mean())).sum() / sxx)
        alpha = float(y.mean() - beta * xb.mean())  # per-day Jensen's alpha
        resid = y - alpha - beta * xb
        s2 = float((resid**2).sum() / (n - 2))
        se_alpha = float(np.sqrt(s2 * (1 / n + xb.mean() ** 2 / sxx)))
        rows[c] = {
            "Beta": beta,
            "Alpha (ann.)": alpha * k,
            "Alpha t-stat": alpha / se_alpha if se_alpha > 0 else np.nan,
            "R²": float(np.corrcoef(xb, y)[0, 1] ** 2),
            "Correlation": float(np.corrcoef(rets[c], rb)[0, 1]),
            "Sharpe ratio": float(base.loc[c, "Sharpe ratio"]),
            "Up capture": float(rets[c][up].mean() / rb[up].mean()),
            "Down capture": float(rets[c][down].mean() / rb[down].mean()),
            "Avg return (ann.)": float(rets[c].mean() * k),
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- #
# Portfolio construction
# --------------------------------------------------------------------------- #
def portfolio_value(
    prices: pd.DataFrame, weights, rebalance: str | None = None, start_value: float = 100.0
) -> pd.Series:
    """Value of a portfolio of the given ETFs over time.

    weights:   one weight per column of `prices` (rescaled to sum to 1).
    rebalance: None for buy and hold, or a pandas period code ("M", "Q", "Y").
               Weights are reset at the close of the last trading day of each period.
    """
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    rets = prices.pct_change().fillna(0.0).to_numpy()

    if rebalance:
        periods = prices.index.to_period(rebalance)
        is_period_end = np.append(periods[1:] != periods[:-1], False)
    else:
        is_period_end = np.zeros(len(prices), dtype=bool)

    holdings = w * start_value  # money held in each ETF
    values = np.empty(len(prices))
    for i in range(len(prices)):
        holdings = holdings * (1 + rets[i])  # each holding grows with its own return
        values[i] = holdings.sum()
        if is_period_end[i]:
            holdings = values[i] * w  # sell winners / buy losers back to target weights
    return pd.Series(values, index=prices.index, name="Portfolio")


def annualised_inputs(prices: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Annualised mean returns (mu) and covariance matrix (cov) of daily returns."""
    rets = prices.pct_change().dropna()
    k = periods_per_year(prices.index)
    return rets.mean().to_numpy() * k, rets.cov().to_numpy() * k


def risk_contributions(weights, cov: np.ndarray) -> np.ndarray:
    """Share of portfolio variance coming from each holding (sums to 1)."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return w * (cov @ w) / (w @ cov @ w)


NO_LIMITS = (0.0, 1.0)  # (minimum, maximum) weight per ETF


def limits_feasible(n: int, limits: tuple[float, float]) -> bool:
    """Can n weights between lo and hi add up to 100%?"""
    lo, hi = limits
    return 0 <= lo <= hi <= 1 and n * lo <= 1 + 1e-9 and n * hi >= 1 - 1e-9


def _solve(objective, n: int, extra_constraints=(), limits=NO_LIMITS) -> np.ndarray:
    """Minimise `objective` over fully invested weights (sum = 100%), each between the limits."""
    res = minimize(
        objective,
        np.full(n, 1.0 / n),  # equal weight always satisfies feasible limits
        method="SLSQP",
        bounds=[limits] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}, *extra_constraints],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def min_volatility_weights(cov: np.ndarray, limits=NO_LIMITS) -> np.ndarray:
    return _solve(lambda w: w @ cov @ w, len(cov), limits=limits)


def max_sharpe_weights(mu: np.ndarray, cov: np.ndarray, rf: float = 0.0, limits=NO_LIMITS) -> np.ndarray:
    return _solve(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), len(mu), limits=limits)


def risk_parity_weights(cov: np.ndarray) -> np.ndarray:
    """Weights where every holding contributes the same share of risk.

    Solved with the standard convex formulation: minimise ½·w'Σw − (1/n)·Σ log(w),
    then rescale to sum to 1. Weight limits don't apply: the weights are fully
    determined by the equal-risk condition.
    """
    n = len(cov)
    res = minimize(
        lambda w: 0.5 * w @ cov @ w - np.log(w).sum() / n,
        np.full(n, 1.0 / n),
        method="SLSQP",
        bounds=[(1e-10, None)] * n,
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    w = np.clip(res.x, 1e-12, None)
    return w / w.sum()


def max_diversification_weights(cov: np.ndarray, limits=NO_LIMITS) -> np.ndarray:
    """Weights maximising the diversification ratio: Σ w·σ  ÷  portfolio σ."""
    vols = np.sqrt(np.diag(cov))
    return _solve(lambda w: -(w @ vols) / np.sqrt(w @ cov @ w), len(cov), limits=limits)


TANGENCY = "Max Sharpe (tangency)"
STRATEGIES = ["Equal weight", "Min volatility", TANGENCY, "Risk parity", "Max diversification"]


def strategy_weights(
    mu: np.ndarray, cov: np.ndarray, rf: float, limits=NO_LIMITS
) -> dict[str, np.ndarray]:
    """Weights for every preset strategy (limits apply to the three optimised ones)."""
    n = len(mu)
    return {
        "Equal weight": np.full(n, 1.0 / n),
        "Min volatility": min_volatility_weights(cov, limits),
        TANGENCY: max_sharpe_weights(mu, cov, rf, limits),
        "Risk parity": risk_parity_weights(cov),
        "Max diversification": max_diversification_weights(cov, limits),
    }


def capm_expected_returns(
    prices: pd.DataFrame, bench: pd.Series, rates: pd.Series | None, market_premium: float
) -> np.ndarray:
    """CAPM-implied expected returns: risk-free rate + beta x market risk premium.

    Beta is each ETF's regression beta on the benchmark (daily excess returns), and
    `market_premium` is the assumed annual return of the benchmark above cash (e.g. 0.05).
    """
    allp = prices.assign(**{BENCH_COL: bench})
    ex = excess_returns(allp, rates)
    xb = ex[BENCH_COL]
    betas = ex[prices.columns].apply(lambda y: np.cov(y, xb)[0, 1] / np.var(xb, ddof=1))
    return average_rate(rates, allp.index) + betas.to_numpy() * market_premium


@dataclass
class Frontier:
    assets: pd.DataFrame  # per ETF: "Return", "Volatility" (annualised)
    curve: pd.DataFrame  # points on the efficient frontier: "Return", "Volatility"
    curve_weights: pd.DataFrame  # weights at each frontier point (same row order as curve)
    presets: pd.DataFrame  # weights of each preset strategy, one column per strategy
    mu: np.ndarray  # annualised expected returns used by the optimiser
    cov: np.ndarray  # annualised covariance matrix
    rf: float  # risk-free rate used for Sharpe ratios

    def stats(self, weights) -> tuple[float, float]:
        """(expected annual return, annual volatility) of a weight vector."""
        w = np.asarray(weights, dtype=float)
        w = w / w.sum()
        return float(w @ self.mu), float(np.sqrt(w @ self.cov @ w))


def efficient_frontier(
    prices: pd.DataFrame,
    rf: float = 0.0,
    n_points: int = 40,
    mu: np.ndarray | None = None,
    limits: tuple[float, float] = NO_LIMITS,
) -> Frontier:
    """Fully invested mean-variance efficient frontier plus preset portfolios.

    mu:     expected annual returns; defaults to historical average daily returns, annualised.
    limits: minimum and maximum weight per ETF (default 0-100%: long-only, no other limits).
    Risk always comes from the historical covariance of daily returns, annualised.
    """
    hist_mu, cov = annualised_inputs(prices)
    mu = hist_mu if mu is None else np.asarray(mu, dtype=float)
    cols, n = list(prices.columns), len(prices.columns)
    presets = strategy_weights(mu, cov, rf, limits)
    w_min = presets["Min volatility"]
    w_top = _solve(lambda w: -(w @ mu), n, limits=limits)  # highest return within the limits

    # Trace the frontier: for each target return, find the lowest-volatility mix.
    points, weights = [], []
    for target in np.linspace(w_min @ mu, w_top @ mu, n_points):
        w = _solve(lambda w: w @ cov @ w, n,
                   [{"type": "eq", "fun": lambda w, t=target: w @ mu - t}], limits)
        points.append((float(w @ mu), float(np.sqrt(w @ cov @ w))))
        weights.append(w)

    curve = pd.DataFrame(points, columns=["Return", "Volatility"])
    curve_weights = pd.DataFrame(weights, columns=cols)
    keep = curve["Volatility"].diff().fillna(1) > -1e-9  # drop any solver hiccups
    return Frontier(
        assets=pd.DataFrame({"Return": mu, "Volatility": np.sqrt(np.diag(cov))}, index=cols),
        curve=curve[keep].reset_index(drop=True),
        curve_weights=curve_weights[keep].reset_index(drop=True),
        presets=pd.DataFrame(presets, index=cols),
        mu=mu,
        cov=cov,
        rf=rf,
    )


@dataclass
class OutOfSample:
    split_date: pd.Timestamp
    train: pd.DataFrame  # prices used to choose the weights
    test: pd.DataFrame  # prices used to evaluate them
    weights: pd.DataFrame  # one column per strategy, chosen on `train`
    values: pd.DataFrame  # each strategy's value over `test`, starting at 100
    summary: pd.DataFrame  # in-sample vs out-of-sample statistics


def out_of_sample_test(
    prices: pd.DataFrame,
    rf_rates: pd.Series | None,
    rebalance: str | None,
    limits: tuple[float, float] = NO_LIMITS,
    bench: pd.Series | None = None,
    market_premium: float | None = None,
) -> OutOfSample:
    """Choose weights on the first half of the period, then test them on the second half.

    With `bench` and `market_premium`, expected returns are CAPM-implied (betas estimated
    on the first half only); otherwise they are first-half historical averages.
    """
    mid = len(prices) // 2
    train, test = prices.iloc[: mid + 1], prices.iloc[mid:]
    if len(train) < 60 or len(test) < 60:
        raise DataError(
            "The out-of-sample test needs at least about 6 months of shared data. "
            "Try a longer period."
        )
    rf_train, rf_test = average_rate(rf_rates, train.index), average_rate(rf_rates, test.index)
    mu, cov = annualised_inputs(train)
    if bench is not None and market_premium is not None:
        mu = capm_expected_returns(train, bench.loc[train.index], rf_rates, market_premium)
    weights = pd.DataFrame(strategy_weights(mu, cov, rf_train, limits), index=prices.columns)

    in_vals = pd.DataFrame({s: portfolio_value(train, weights[s], rebalance) for s in weights})
    out_vals = pd.DataFrame({s: portfolio_value(test, weights[s], rebalance) for s in weights})
    m_in, m_out = compute_metrics(in_vals, rf_train), compute_metrics(out_vals, rf_test)
    summary = pd.DataFrame(
        {
            "Sharpe (first half)": m_in["Sharpe ratio"],
            "Sharpe (second half)": m_out["Sharpe ratio"],
            "Return (second half, ann.)": m_out["Annualised return"],
            "Volatility (second half)": m_out["Annualised volatility"],
            "Max drawdown (second half)": m_out["Max drawdown"],
        }
    )
    return OutOfSample(test.index[0], train, test, weights, out_vals, summary)
