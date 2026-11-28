"""ETF Comparison Tool - a Streamlit app.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics as an

st.set_page_config(page_title="ETF Comparison Tool", page_icon="📈", layout="wide")

# Fixed colour order: each ETF keeps the colour of its position in the input.
# Violet is reserved for "Your portfolio" and grey for the benchmark / "Other".
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#e34948"]
PORTFOLIO_COLOR = "#6250d6"
BENCHMARK_COLOR = "#8a8984"
OTHER_COLOR = "#c3c2b7"
INK = "#0b0b0b"
GRID = "rgba(128,128,128,.2)"
BASE_CURRENCIES = ["USD", "EUR", "GBP", "CHF", "CAD", "AUD", "JPY"]
PERIODS = list(an.PERIOD_YEARS)
DEFAULT_BENCHMARK = "IUSQ.DE"  # iShares MSCI ACWI UCITS ETF on Xetra: global equities
MAX_TICKERS = 10
CASH, CASH_KEY = "Cash", "w__cash__"
PRESET_SYMBOLS = {
    "Equal weight": "x",
    "Min volatility": "diamond",
    an.TANGENCY: "star",
    "Risk parity": "triangle-up",
    "Max diversification": "triangle-down",
}
PRESET_HELP = {
    "Equal weight": "The same weight in every holding.",
    "Min volatility": "The mix with the lowest historical volatility.",
    an.TANGENCY: "The mix with the best historical return above cash per unit of risk: where "
    "the Capital Market Line touches the efficient frontier.",
    "Risk parity": "Every holding contributes the same share of the portfolio's risk. "
    "Weight limits don't apply: the equal-risk rule fixes the weights.",
    "Max diversification": "The mix that gains most from low correlations between holdings.",
}

st.markdown(
    """
    <style>
      .block-container {max-width: 1200px; padding-top: 2.5rem;}
      h1 {font-weight: 700; letter-spacing: -0.02em;}
      .lead {color: #6b6b66; font-size: 1.05rem; max-width: 60rem; margin-bottom: 1.5rem;}
      [data-testid="stForm"] {border: 1px solid rgba(128,128,128,.25); border-radius: 12px;}
      h3 {margin-top: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("ETF Comparison Tool")
st.markdown(
    '<div class="lead">Compare up to 10 ETFs side by side and combine them into a portfolio. '
    "See performance indexed to 100, risk/return metrics, how closely the funds move "
    "together, how a portfolio would have performed against a benchmark, and which mixes "
    "were most efficient. Prices are split- and dividend-adjusted closes from Yahoo Finance; "
    "Sharpe ratios use the actual cash rate of your base currency.</div>",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Cached data access (downloads are reused for 6 hours)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_ticker(ticker: str) -> an.TickerData:
    return an.fetch_ticker(ticker)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def search_yahoo(query: str) -> pd.DataFrame:
    return an.search_listings(query)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def resolve(text: str, preferred_suffix: str) -> tuple[str, str | None]:
    """What the user typed -> Yahoo symbol (adds European exchange suffixes, looks up ISINs)."""
    return an.resolve_ticker(text, preferred_suffix, load_ticker, search_yahoo)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_fx(src: str, dst: str) -> pd.Series:
    return an.fetch_fx(src, dst)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_risk_free(currency: str) -> an.RiskFree:
    return an.fetch_risk_free(currency)


@st.cache_data(show_spinner=False)
def get_frontier(prices: pd.DataFrame, rf: float, mu: tuple | None, limits: tuple) -> an.Frontier:
    return an.efficient_frontier(prices, rf, mu=None if mu is None else np.array(mu), limits=limits)


@st.cache_data(show_spinner=False)
def get_out_of_sample(prices: pd.DataFrame, rf_rates, rebalance, limits, bench, premium) -> an.OutOfSample:
    return an.out_of_sample_test(prices, rf_rates, rebalance, limits, bench, premium)


def load_in_base(ticker: str, base_ccy: str) -> tuple[pd.Series, str | None]:
    """Prices of `ticker` in the base currency, plus a note if it was converted."""
    td = load_ticker(ticker)
    if td.currency == base_ccy:
        return td.prices, None
    fx = load_fx(td.currency, base_ccy)
    return an.convert_currency(td.prices, fx), f"{ticker} ({td.currency}→{base_ccy})"


def parse_tickers(text: str) -> list[str]:
    seen: list[str] = []
    for t in re.split(r"[,\s;]+", text.upper()):
        t = t.strip()
        if t and t not in seen:
            seen.append(t)
    return seen


def to_percent_ints(w: pd.Series) -> pd.Series:
    """Whole-number percentages that add up to exactly 100 (largest remainder method)."""
    raw = w / w.sum() * 100
    out = np.floor(raw).astype(int)
    short = 100 - int(out.sum())
    out[(raw - out).sort_values(ascending=False).index[:short]] += 1
    return out


# --------------------------------------------------------------------------- #
# Display helpers
# --------------------------------------------------------------------------- #
PCT_COLS = ["Total return", "Annualised return", "Annualised volatility", "Max drawdown"]


def show_metrics(metrics: pd.DataFrame, index_name: str) -> None:
    table = metrics.copy()
    table[PCT_COLS] = table[PCT_COLS] * 100
    table.index.name = index_name
    config = {c: st.column_config.NumberColumn(format="%.1f%%") for c in PCT_COLS}
    config["Sharpe ratio"] = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(table, width="stretch", column_config=config)


def base_layout(fig: go.Figure, height: int, **kwargs) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        **kwargs,
    )
    return fig


def line_chart(df: pd.DataFrame, colors: list[str], y_title: str,
               dashes: list[str] | None = None) -> go.Figure:
    fig = go.Figure()
    dashes = dashes or ["solid"] * len(df.columns)
    for col, color, dash in zip(df.columns, colors, dashes):
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col], name=col, mode="lines",
            line=dict(color=color, width=2, dash=dash), hovertemplate="%{y:.1f}",
        ))
    fig.add_hline(y=100, line=dict(color="rgba(128,128,128,.5)", width=1, dash="dot"))
    return base_layout(
        fig, 440, hovermode="x unified",
        xaxis=dict(showgrid=False, title=None),
        yaxis=dict(gridcolor=GRID, title=y_title, zeroline=False),
    )


def fmt_weights(weights: pd.Series) -> str:
    return ", ".join(f"{t} {w:.0%}" for t, w in weights.items() if w >= 0.005)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
with st.form("inputs"):
    c1, c2, c3, c4, c5 = st.columns([2.6, 2, 1.2, 1.3, 1], vertical_alignment="bottom")
    ticker_text = c1.text_input(
        f"ETFs: tickers or ISINs (2–{MAX_TICKERS})",
        value="EUNL.DE, IS3N.DE, EUNH.DE",  # MSCI World, Emerging Markets, euro govt bonds
        help="Separate with commas. US tickers (SPY), European tickers with or without their "
        "exchange suffix (VWCE or VWCE.DE, SWDA.MI, CSPX.L) or ISINs (IE00BK5BQT80) all work. "
        "Every tab, including the Portfolio builder, uses this list.",
    )
    period = c2.radio("Period", PERIODS, index=2, horizontal=True)
    base_ccy = c3.selectbox(
        "Base currency",
        BASE_CURRENCIES,
        index=BASE_CURRENCIES.index("EUR"),
        help="All prices are converted to this currency so returns are comparable.",
    )
    manual_rf = c4.number_input(
        "Risk-free rate (%)",
        value=None,
        min_value=-5.0,
        max_value=25.0,
        step=0.25,
        placeholder="Auto",
        help="Leave empty to use the actual cash rate of the base currency over the period "
        "(e.g. US T-bills, SONIA, ECB deposit rate). Type a number to use your own annual rate.",
    )
    c5.form_submit_button("Compare", type="primary", width="stretch")
    e1, _ = st.columns([2.6, 5.5])
    exchange = e1.selectbox(
        "Preferred European exchange",
        list(an.EXCHANGES),
        help="European ETFs are listed on several exchanges, each with its own Yahoo suffix "
        "(.DE, .MI, .AS, .PA, .L, .SW). For tickers typed without a suffix and for ISINs, this "
        "exchange is tried first. US tickers like SPY are always found as typed.",
    )

with st.expander("Find a ticker: search by fund name or ISIN"):
    query = st.text_input(
        "Search Yahoo Finance", placeholder="e.g. Vanguard FTSE All-World, MSCI World, IE00B4L5Y983",
        label_visibility="collapsed",
    )
    if query.strip():
        try:
            found = search_yahoo(query.strip())
        except an.DataError as exc:
            st.warning(str(exc))
        else:
            if found.empty:
                st.caption("No listings found. Try a shorter name or the ISIN.")
            else:
                st.dataframe(found, hide_index=True, width="stretch")
                st.caption("Copy a **Symbol** into the box above. The same ETF often trades on several "
                           "exchanges; pick the one in the currency you invest in.")

# Resolve what was typed (bare European tickers, ISINs) into Yahoo symbols.
resolved_notes: list[str] = []
tickers: list[str] = []
try:
    with st.spinner("Looking up tickers…"):
        for typed in parse_tickers(ticker_text)[:MAX_TICKERS + 1]:
            symbol, note = resolve(typed, an.EXCHANGES[exchange])
            if note:
                resolved_notes.append(note)
            if symbol not in tickers:
                tickers.append(symbol)
except an.DataError as exc:
    st.error(str(exc))
    st.stop()

if len(tickers) < 2:
    st.info("Enter at least two ETF tickers to compare.")
    st.stop()
if len(tickers) > MAX_TICKERS:
    st.error(f"Please enter at most {MAX_TICKERS} tickers (you entered {len(tickers)}).")
    st.stop()

# Each ETF keeps one look everywhere. The first 7 get their own colour; numbers 8-10 reuse
# those colours with a dashed line / diamond marker, so no two ETFs ever look the same.
etf_color = {t: COLORS[i % len(COLORS)] for i, t in enumerate(tickers)}
etf_dash = {t: "solid" if i < len(COLORS) else "dash" for i, t in enumerate(tickers)}
etf_symbol = {t: "circle" if i < len(COLORS) else "diamond" for i, t in enumerate(tickers)}


# --------------------------------------------------------------------------- #
# Load, convert, align
# --------------------------------------------------------------------------- #
converted: dict[str, pd.Series] = {}
fx_notes: dict[str, str] = {}


def load_many(symbols: list[str]) -> dict[str, pd.Series]:
    for t in symbols:
        if t not in converted:
            converted[t], note = load_in_base(t, base_ccy)
            if note:
                fx_notes[t] = note
    return {t: converted[t] for t in symbols}


try:
    with st.spinner("Fetching data…"):
        prices = an.align_common_period(load_many(tickers), period)
except an.DataError as exc:
    st.error(str(exc))
    st.stop()

# Risk-free rate: the user's own number, or the historical cash rate of the base currency.
rf_warning = None
if manual_rf is not None:
    rf_rates = pd.Series(manual_rf / 100, index=[pd.Timestamp("1900-01-01")])
    rf_source = "your own rate"
else:
    try:
        with st.spinner("Fetching cash rates…"):
            risk_free = load_risk_free(base_ccy)
        rf_rates, rf_source = risk_free.rates, risk_free.source
    except an.DataError as exc:
        rf_rates, rf_source = None, None
        rf_warning = (
            f"Couldn't download a cash rate for {base_ccy}, so 0% is used. "
            "Type a rate in **Risk-free rate** to override."
        )
        rf_error_detail = str(exc)


def describe_rf(index: pd.DatetimeIndex) -> str:
    if rf_rates is None:
        return "Risk-free rate: **0%**"
    text = f"Risk-free rate: **{an.average_rate(rf_rates, index):.2%}** a year on average ({rf_source})"
    if manual_rf is None and rf_rates.index[-1] < index[-1] - pd.Timedelta(days=60):
        text += f", latest data {rf_rates.index[-1]:%b %Y}"
    return text


rf_cmp = an.average_rate(rf_rates, prices.index)
metrics = an.compute_metrics(prices, rf_cmp)
indexed = an.normalise(prices)
corr = an.correlation(prices)

# Describe the window actually used
start, end = prices.index[0], prices.index[-1]
msg = f"**{start:%d %b %Y} → {end:%d %b %Y}** · {len(prices):,} shared trading days · all values in {base_ccy}"
years = an.PERIOD_YEARS[period]
first_dates = {t: converted[t].index[0] for t in tickers}
limiting = max(first_dates, key=first_dates.get)
cutoff = None if years is None else pd.Timestamp.today().normalize() - pd.DateOffset(years=years)
if (cutoff is None and len(set(first_dates.values())) > 1) or (
    cutoff is not None and first_dates[limiting] > cutoff
):
    msg += (
        f"  \nStart date is limited by **{limiting}**, which only has data from "
        f"{first_dates[limiting]:%d %b %Y}; all ETFs are compared over the same dates."
    )
if resolved_notes:
    msg += "  \nFound as: " + ", ".join(resolved_notes) + "."
notes = [fx_notes[t] for t in tickers if t in fx_notes]
if notes:
    msg += "  \nCurrency converted: " + ", ".join(notes) + "."
msg += "  \n" + describe_rf(prices.index)
st.caption(msg)
if rf_warning:
    st.warning(rf_warning)
    with st.expander("Why couldn't the cash rate be downloaded?"):
        st.code(rf_error_detail, language=None, wrap_lines=True)


def show_data_warnings(df: pd.DataFrame) -> None:
    types = {t: load_ticker(t).instrument_type for t in df.columns}
    for w in an.data_quality_warnings(df, types):
        st.warning(w, icon="⚠️")


show_data_warnings(prices)

tab_perf, tab_corr, tab_port, tab_bench, tab_method = st.tabs(
    ["Performance", "Correlation", "Portfolio builder", "Benchmark & CAPM", "Methodology"]
)

# --------------------------------------------------------------------------- #
# Tab 1: Performance
# --------------------------------------------------------------------------- #
with tab_perf:
    st.subheader("Performance (indexed to 100)")
    st.plotly_chart(
        line_chart(indexed, [etf_color[t] for t in tickers], f"Index (start = 100, {base_ccy})",
                   [etf_dash[t] for t in tickers]),
        width="stretch",
    )
    st.subheader("Key metrics")
    show_metrics(metrics, "ETF")

# --------------------------------------------------------------------------- #
# Tab 2: Correlation
# --------------------------------------------------------------------------- #
with tab_corr:
    st.subheader("Correlation of daily returns")
    st.caption(
        "+1 means two ETFs move in lockstep, 0 means unrelated, −1 means they move in "
        "opposite directions. Lower correlation means more diversification."
    )
    heat = px.imshow(
        corr,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale=[[0, "#eb6834"], [0.5, "#e8e8e6"], [1, "#2a78d6"]],
        aspect="equal",
    )
    base_layout(heat, 120 + 70 * len(corr), coloraxis_colorbar=dict(title="ρ", thickness=12))
    heat.update_xaxes(title=None, side="bottom")
    heat.update_yaxes(title=None)
    left, _ = st.columns([1.2, 1])
    with left:
        st.plotly_chart(heat, width="stretch")

# --------------------------------------------------------------------------- #
# Tab 4: Methodology (written before tab 3 so it always renders)
# --------------------------------------------------------------------------- #
with tab_method:
    st.markdown(
        """
**Data**
- **Prices:** adjusted closing prices from Yahoo Finance (splits and dividends reinvested),
  converted to the base currency with daily exchange rates. Prices quoted in pence
  (e.g. some `.L` listings) are converted to pounds first.
- **Finding ETFs:** Yahoo Finance lists European ETFs with an exchange suffix (e.g. VWCE.DE on Xetra,
  SWDA.MI in Milan). A ticker typed without a suffix is tried in the US first; if it isn't found there or
  isn't an ETF, the European exchanges are tried, starting with your preferred one. An ISIN is looked up
  with Yahoo's search, choosing the ETF listing on your preferred exchange where available. The caption
  under the inputs shows what each entry was resolved to.
- **Period:** all ETFs are compared over identical dates, starting from the latest launch date
  among them (or the start of the chosen period, if later). Only days when every ETF traded are used.
- **Risk-free rate:** the average cash rate of the base currency over the same dates: for EUR, €STR from the
  European Central Bank (and the ECB deposit facility rate before October 2019, when €STR began); the US
  13-week Treasury bill (USD) from Yahoo Finance; SONIA (GBP) or OECD call money rates (CHF, CAD, AUD, JPY)
  from FRED, which is also the fallback for EUR and USD. You can type your own rate instead.

**Metrics**
- **Total return:** end price ÷ start price − 1.
- **Annualised return:** the compound annual growth rate (CAGR) over the period.
- **Annualised volatility:** standard deviation of daily returns × √(trading days per year).
- **Sharpe ratio:** (average annual return − risk-free rate) ÷ annualised volatility, where the average
  annual return is the average daily return × trading days per year. This is the standard definition and the
  one the optimiser maximises. It uses the average (arithmetic) return, so it is not exactly
  (CAGR − risk-free rate) ÷ volatility; the arithmetic average is always at least as high as the CAGR.
- **Max drawdown:** the largest peak-to-trough fall in value over the period.
- **Correlation:** Pearson correlation of daily returns.

**Benchmark & CAPM** (daily returns over the same dates as the portfolio)
- **Beta and alpha:** a regression of the holding's daily excess returns (return minus the cash rate) on the
  benchmark's excess returns. Beta is the slope (sensitivity to the market); alpha is the intercept times
  periods per year (Jensen's alpha: return not explained by beta). The *alpha t-stat* is alpha divided by its
  standard error; a magnitude above about 2 suggests alpha is distinguishable from zero.
- **R²:** the share of the holding's variance explained by the benchmark (the rest is unsystematic risk).
- **Sharpe ratio:** as defined above, over the same dates as the portfolio.
- **Up / down capture:** the average return on days the benchmark rose (fell), divided by the benchmark's.
- **Security Market Line:** risk-free rate + beta × (benchmark return − risk-free rate). Holdings above the line
  have a positive alpha. The chart uses average (arithmetic) returns so that the vertical gap equals alpha.

**Portfolio builder**
- **Rebalancing:** at the close of the last trading day of each month, quarter or year, holdings
  are reset to the target weights. "Buy & hold" never rebalances, so weights drift with performance.
  Trading costs and taxes are ignored.
- **Benchmark:** converted to the same currency and compared over the same dates as the portfolio.
- **Efficient frontier:** mean-variance optimisation (Markowitz) using the historical average return
  and covariance of daily returns, annualised. Long-only (0–100% per ETF) and fully invested.
  The frontier uses average (arithmetic) returns, like the Sharpe ratio, so its returns differ slightly
  from the compound (CAGR) "Annualised return" in the metrics tables.
- **Weight limits:** an optional minimum and maximum per ETF. They apply to Min volatility, Max Sharpe,
  Max diversification, the efficient frontier and the out-of-sample test (not to Equal weight or Risk parity,
  whose weights are fixed by their own rule). Without limits, optimisers typically give most ETFs 0%: they
  concentrate in the few with the best historical trade-off, and drop near-duplicates.
- **Expected returns:** either each ETF's historical average return, or CAPM-implied returns:
  risk-free rate + beta × market risk premium, with beta estimated against the benchmark and the premium
  set by you. Historical averages are very noisy, which is the main reason optimised weights are unstable;
  CAPM-implied returns are a standard, more stable starting point (Black-Litterman builds on the same idea).
  Volatilities and correlations always come from the historical data.
- **Presets:** *Min volatility* has the lowest risk; *Max Sharpe (tangency)* the best return above cash
  per unit of risk; *Risk parity* gives every holding an equal share of portfolio risk; *Max diversification*
  maximises the ratio of the holdings' weighted average volatility to the portfolio's volatility.
- **Capital Market Line:** the straight line from the risk-free rate that touches the efficient frontier
  at the tangency (Max Sharpe) portfolio. Every point on it is the tangency portfolio mixed with cash, and
  it lies above the frontier everywhere else: for any level of risk, tangency + cash gives the highest
  expected return. The *tangency portfolio + cash* preset puts you on this line at a chosen volatility
  (no borrowing, so up to the tangency portfolio's own volatility).
- **Cash:** earns the risk-free rate day by day and has no volatility.
- **Up to 10 ETFs:** the first seven each get their own colour; ETFs 8–10 reuse those colours with a dashed
  line or diamond marker. In the allocation transition map they are grouped as "Other".
- **Data checks:** a warning appears if a holding has annualised volatility above 100%, a one-day move
  larger than 40%, or is not classified as an ETF by Yahoo Finance; these usually mean a wrong ticker.
- **Allocation transition map:** the weights of each efficient portfolio, from lowest to highest risk.
- **Out-of-sample test:** each preset's weights are chosen using only the first half of the period,
  then held (with your rebalancing choice) through the second half, which they have never seen.

*For information only; past performance does not predict future results. Not investment advice.*
        """
    )

# --------------------------------------------------------------------------- #
# Tab 3: Portfolio builder
# --------------------------------------------------------------------------- #
with tab_port:
    st.subheader("Build a portfolio")
    st.caption(
        f"The portfolio is built from the ETFs entered at the top (up to {MAX_TICKERS}; for fixed "
        "income add bond ETFs such as AGG, IEF, TLT, TIP for inflation-linked Treasuries, IGLT.L "
        "or AGGG.L). Set the weights or pick a preset, and compare the result with a benchmark "
        "over the same dates. The **Cash** weight earns the risk-free rate."
    )
    holdings = tickers

    h2, h3 = st.columns([1, 1])
    bench_ticker = h2.text_input(
        "Benchmark (optional)",
        value=DEFAULT_BENCHMARK,
        help="E.g. IUSQ.DE (MSCI ACWI, global equities), EUNL.DE (MSCI World), SPY (US equities). "
        "Leave empty for no benchmark.",
    ).strip().upper()
    rebalance_label = h3.selectbox("Rebalancing", list(an.REBALANCE), index=2)
    rebalance = an.REBALANCE[rebalance_label]

    port_prices = prices

    # Benchmark: compared over the dates where portfolio and benchmark both have prices.
    bench_series = None
    if bench_ticker:
        try:
            with st.spinner(f"Fetching {bench_ticker}…"):
                bench_raw, _ = load_in_base(bench_ticker, base_ccy)
            joined = port_prices.join(bench_raw.rename("__bench__"), how="inner")
            if len(joined) < 60:
                st.warning(f"{bench_ticker} has too little data over this period, so it isn't shown.")
            else:
                port_prices = joined.drop(columns="__bench__")
                bench_series = joined["__bench__"]
        except an.DataError as exc:
            st.warning(f"Benchmark not shown: {exc}")

    pstart, pend = port_prices.index[0], port_prices.index[-1]
    rf_port = an.average_rate(rf_rates, port_prices.index)
    st.caption(
        f"**{pstart:%d %b %Y} → {pend:%d %b %Y}** · {len(port_prices):,} shared trading days · "
        + describe_rf(port_prices.index)
    )

    # ---- Optimisation settings: weight limits and expected returns ------------
    st.markdown("**Optimisation settings**")
    o1, o2, o3, o4 = st.columns([1, 1, 1.5, 1], vertical_alignment="bottom")
    min_w = o1.number_input(
        "Min weight per ETF (%)", 0.0, 50.0, 0.0, 1.0, key="min_w",
        help="Applies to Min volatility, Max Sharpe, Max diversification, the frontier and the "
        "out-of-sample test. E.g. 5% means no ETF can be dropped entirely.",
    )
    max_w = o2.number_input(
        "Max weight per ETF (%)", 1.0, 100.0, 100.0, 1.0, key="max_w",
        help="E.g. 30% stops the optimiser putting most of the money in one or two ETFs.",
    )
    mu_mode = o3.radio(
        "Expected returns", ["Historical average", "CAPM-implied"], horizontal=True, key="mu_mode",
        help="Historical: each ETF's average return over the period. CAPM-implied: risk-free rate "
        "+ beta × market risk premium, using each ETF's beta to the benchmark. CAPM-implied "
        "returns don't chase whatever did best recently, so the optimised mixes are more stable.",
    )
    premium = o4.number_input(
        "Market risk premium (%)", 0.0, 15.0, 5.0, 0.5, key="mrp",
        disabled=mu_mode != "CAPM-implied",
        help="The benchmark's assumed annual return above cash. Long-run assumptions for "
        "global equities are commonly around 4–6%.",
    )

    limits = (min_w / 100, max_w / 100)
    if not an.limits_feasible(len(holdings), limits):
        st.warning(
            f"With {len(holdings)} ETFs, weights between {min_w:.0f}% and {max_w:.0f}% can't add up "
            f"to 100% (the minimum must be at most {100 / len(holdings):.0f}% and the maximum at "
            "least that), so no limits are applied."
        )
        limits = an.NO_LIMITS
    mu_capm = None
    if mu_mode == "CAPM-implied":
        if bench_series is None:
            st.warning("CAPM-implied returns need a benchmark, so historical averages are used.")
        else:
            mu_capm = tuple(an.capm_expected_returns(port_prices, bench_series, rf_rates, premium / 100))
    mu_label = "historical average" if mu_capm is None else f"CAPM-implied, {premium:.1f}% premium"

    with st.spinner("Optimising…"):
        frontier = get_frontier(port_prices, rf_port, mu_capm, limits)
    ret_t, vol_t = frontier.stats(frontier.presets[an.TANGENCY])

    b_ret = b_vol = None
    if bench_series is not None:
        b_mu, b_cov = an.annualised_inputs(bench_series.to_frame())
        b_ret, b_vol = float(b_mu[0]), float(np.sqrt(b_cov[0, 0]))
        if mu_capm is not None:
            b_ret = rf_port + premium / 100  # beta 1 by definition

    # Weights live in session state so the preset buttons can move the sliders.
    # They reset to equal weights (no cash) whenever the list of holdings changes.
    weight_keys = {t: f"w_{t}" for t in holdings} | {CASH: CASH_KEY}
    if st.session_state.get("weights_for") != holdings:
        equal = to_percent_ints(pd.Series(1.0, index=holdings))
        for t in holdings:
            st.session_state[f"w_{t}"] = int(equal[t])
        st.session_state[CASH_KEY] = 0
        st.session_state["weights_for"] = holdings

    def set_weights(weights: pd.Series, cash: float = 0.0) -> None:
        full = pd.concat([weights / weights.sum() * (1 - cash), pd.Series({CASH: cash})])
        for name, w in to_percent_ints(full).items():
            st.session_state[weight_keys[name]] = int(w)

    st.markdown("**Presets**")
    for col, name in zip(st.columns(len(an.STRATEGIES)), an.STRATEGIES):
        col.button(name, width="stretch", help=PRESET_HELP[name],
                   on_click=set_weights, args=(frontier.presets[name],))

    # Capital Market Line preset: tangency portfolio + cash at a chosen volatility.
    st.markdown("**On the Capital Market Line: tangency portfolio + cash**")
    if vol_t <= 0 or ret_t <= rf_port:
        st.caption(
            "Not available: over this period the tangency portfolio's expected return did not "
            "beat the risk-free rate."
        )
    else:
        # The slider keeps a fixed range (a changing range would reset it); targets above the
        # tangency portfolio's own volatility are capped there, because we don't borrow.
        if "cml_target" not in st.session_state:
            default = b_vol if b_vol is not None and b_vol < vol_t else vol_t / 2
            st.session_state["cml_target"] = min(round(default * 100, 1), 40.0)
        m1, m2 = st.columns([4, 1], vertical_alignment="bottom")
        chosen = m1.slider(
            "Target volatility (%)", 0.0, 40.0, step=0.1, key="cml_target",
            help=f"Up to {vol_t:.1%}, the tangency portfolio's own volatility (no borrowing).",
        )
        target = min(chosen, round(vol_t * 100, 1))
        if chosen > target:
            st.caption(
                f"Capped at {target:.1f}%, the tangency portfolio's own volatility: going higher "
                "would mean borrowing."
            )
        share = target / 100 / vol_t
        m2.button("Apply", width="stretch", type="primary",
                  on_click=set_weights, args=(frontier.presets[an.TANGENCY], 1 - share))
        st.caption(
            f"{share:.0%} in the tangency portfolio and {1 - share:.0%} in cash: expected return "
            f"**{rf_port + share * (ret_t - rf_port):.1%}** at {target:.1f}% volatility "
            f"({mu_label}), the highest expected return available at that level of risk."
        )

    st.markdown("**Weights (%)**")
    per_row = 6
    names = holdings + [CASH]
    for i in range(0, len(names), per_row):
        for col, name in zip(st.columns(per_row), names[i:i + per_row]):
            col.slider(name, 0, 100, step=1, key=weight_keys[name])

    raw = pd.Series({n: st.session_state[weight_keys[n]] for n in names}, dtype=float)
    if raw.sum() == 0:
        st.warning("All weights are 0%, so equal weights are used instead.")
        weights_all = pd.Series({**{t: 1 / len(holdings) for t in holdings}, CASH: 0.0})
    else:
        weights_all = raw / raw.sum()
        if round(raw.sum()) != 100:
            st.caption(
                f"Weights add up to {raw.sum():.0f}%, so they've been scaled to 100%: "
                f"{fmt_weights(weights_all)}."
            )
    risky = weights_all[holdings]  # weights of the ETFs (adding up to 100% minus cash)
    cash_w = float(weights_all[CASH])

    def point_stats(risky_w: pd.Series, cash: float) -> tuple[float, float]:
        """Expected return and volatility of ETFs + cash (cash is riskless, earns rf)."""
        w = risky_w.to_numpy()
        return float(w @ frontier.mu + cash * rf_port), float(np.sqrt(w @ frontier.cov @ w))

    # ---- Portfolio vs benchmark ---------------------------------------------
    with_cash = port_prices.assign(**{CASH: an.cash_index(rf_rates, port_prices.index)})
    port = an.portfolio_value(with_cash, weights_all[with_cash.columns], rebalance)
    compare = pd.DataFrame({"Portfolio": port})
    colors = [PORTFOLIO_COLOR]
    if bench_series is not None:
        compare[f"Benchmark ({bench_ticker})"] = an.normalise(bench_series.to_frame()).iloc[:, 0]
        colors.append(BENCHMARK_COLOR)

    st.subheader("Portfolio vs benchmark (indexed to 100)")
    st.plotly_chart(
        line_chart(compare, colors, f"Index (start = 100, {base_ccy})"), width="stretch"
    )
    show_metrics(an.compute_metrics(compare, rf_port), "")

    # ---- Efficient frontier ---------------------------------------------------
    st.subheader("Efficient frontier")
    st.caption(
        "The curve shows the lowest-risk mix of these holdings for each level of expected return "
        f"(fully invested, each ETF between {limits[0]:.0%} and {limits[1]:.0%}), using "
        f"**{mu_label}** expected returns and historical volatilities and correlations. The dashed "
        "Capital Market Line runs from the risk-free rate and touches the curve at the tangency "
        "portfolio (★): the mix with the best return above cash per unit of risk. Every point on "
        "the line is that portfolio combined with cash. History is a guide, not a forecast."
    )
    extra = st.multiselect(
        "Also show on the chart",
        [s for s in an.STRATEGIES if s != an.TANGENCY],
        default=[],
        placeholder="Other presets, e.g. Min volatility, Risk parity",
    )

    holding_color = etf_color
    pct_hover = "Volatility %{x:.1%}<br>Return %{y:.1%}"

    ef = go.Figure()
    ef.add_trace(go.Scatter(
        x=frontier.curve["Volatility"], y=frontier.curve["Return"], mode="lines",
        name="Efficient frontier", line=dict(color="#52514e", width=2),
        hovertemplate=pct_hover + "<extra>Efficient frontier</extra>",
    ))

    x_max = max(frontier.assets["Volatility"].max(), frontier.curve["Volatility"].max(),
                b_vol or 0) * 1.08
    if vol_t > 0:
        slope = (ret_t - rf_port) / vol_t
        ef.add_trace(go.Scatter(
            x=[0, x_max], y=[rf_port, rf_port + slope * x_max], mode="lines",
            name="Capital Market Line", line=dict(color=INK, width=1.25, dash="dash"),
            hovertemplate=pct_hover + "<extra>Capital Market Line</extra>",
        ))

    for t in holdings:
        ef.add_trace(go.Scatter(
            x=[frontier.assets.loc[t, "Volatility"]], y=[frontier.assets.loc[t, "Return"]],
            mode="markers+text", name=t, text=[t], textposition="top center", showlegend=False,
            marker=dict(color=holding_color[t], size=11, symbol=etf_symbol[t],
                        line=dict(color="white", width=2)),
            hovertemplate=pct_hover + f"<extra>{t}</extra>",
        ))
    if bench_series is not None:
        ef.add_trace(go.Scatter(
            x=[b_vol], y=[b_ret], mode="markers+text", name=f"Benchmark ({bench_ticker})",
            text=[f"Benchmark ({bench_ticker})"], textposition="bottom center",
            marker=dict(color=BENCHMARK_COLOR, size=12, symbol="square",
                        line=dict(color="white", width=2)),
            hovertemplate=pct_hover + f"<extra>Benchmark ({bench_ticker})</extra>",
        ))

    def add_point(ret: float, vol: float, weights: pd.Series, label: str, symbol: str,
                  color: str, size: int, text_pos: str | None) -> None:
        ef.add_trace(go.Scatter(
            x=[vol], y=[ret], mode="markers+text" if text_pos else "markers", name=label,
            text=[f" {label} "] if text_pos else None, textposition=text_pos,
            marker=dict(color=color, size=size, symbol=symbol, line=dict(color="white", width=1.5)),
            customdata=[fmt_weights(weights)],
            hovertemplate=pct_hover + "<br>%{customdata}" + f"<extra>{label}</extra>",
        ))

    # Your portfolio first and largest, so a preset drawn on top of it stays visible.
    add_point(*point_stats(risky, cash_w), weights_all, "Your portfolio", "circle",
              PORTFOLIO_COLOR, 18, "middle left")
    for name in extra:
        w = frontier.presets[name]
        add_point(*frontier.stats(w), w, name, PRESET_SYMBOLS[name], INK, 11, None)
    add_point(ret_t, vol_t, frontier.presets[an.TANGENCY], an.TANGENCY, "star", INK, 15,
              "bottom right")

    base_layout(
        ef, 520, showlegend=True,
        xaxis=dict(title="Annualised volatility", tickformat=".0%", range=[0, x_max],
                   gridcolor=GRID, zeroline=False),
        yaxis=dict(title=f"Expected annual return ({mu_label})", tickformat=".0%",
                   gridcolor=GRID, zeroline=False),
    )
    st.plotly_chart(ef, width="stretch")

    # ---- Weights and risk contributions -------------------------------------
    st.markdown("**Weights and risk**")
    wt = pd.DataFrame({"Your portfolio": weights_all}).join(frontier.presets).fillna(0.0) * 100
    if risky.sum() > 0:
        shares = an.risk_contributions(risky, frontier.cov)
        wt["Your risk share"] = pd.Series(shares, index=holdings).reindex(wt.index).fillna(0) * 100
    wt.index.name = "Holding"
    st.dataframe(
        wt, width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.0f%%") for c in wt.columns},
    )
    st.caption(
        "**Your risk share** is how much of your portfolio's volatility comes from each holding. "
        "A holding can have a small weight but a large risk share if it is volatile. "
        "Risk parity sets these shares equal (and ignores the weight limits); cash adds no risk."
    )

    # ---- Allocation transition map ------------------------------------------
    st.subheader("Allocation transition map")
    st.caption(
        "How the efficient portfolio's weights change as you move along the frontier, "
        "from the lowest-risk mix (left) to the highest-return mix (right)."
    )
    tm_weights = frontier.curve_weights.copy()
    shown = holdings[:len(COLORS)]
    if len(holdings) > len(COLORS):
        tm_weights["Other"] = tm_weights[holdings[len(COLORS):]].sum(axis=1)
        shown = shown + ["Other"]
    tm = go.Figure()
    for t in shown:
        color = OTHER_COLOR if t == "Other" else holding_color[t]
        tm.add_trace(go.Scatter(
            x=frontier.curve["Volatility"], y=tm_weights[t] * 100, name=t, mode="lines",
            stackgroup="weights", line=dict(color=color, width=0.5), fillcolor=color,
            hovertemplate="%{y:.0f}%" + f"<extra>{t}</extra>",
        ))
    tm.add_vline(x=vol_t, line=dict(color=INK, width=1, dash="dot"))
    tm.add_annotation(x=vol_t, y=104, text="Tangency", showarrow=False,
                      font=dict(size=11, color=INK), yanchor="bottom")
    base_layout(
        tm, 380, hovermode="x unified",
        xaxis=dict(title="Annualised volatility of the efficient portfolio", tickformat=".1%",
                   showgrid=False),
        yaxis=dict(title="Weight", ticksuffix="%", range=[0, 112], gridcolor=GRID,
                   tickvals=[0, 25, 50, 75, 100]),
    )
    st.plotly_chart(tm, width="stretch")

    # ---- Out-of-sample test -------------------------------------------------
    st.subheader("Out-of-sample test")
    try:
        oos = get_out_of_sample(
            port_prices, rf_rates, rebalance, limits,
            bench_series if mu_capm is not None else None,
            premium / 100 if mu_capm is not None else None,
        )
    except an.DataError as exc:
        st.info(str(exc))
    else:
        st.caption(
            f"Each preset's weights are chosen using only **{oos.train.index[0]:%b %Y} – "
            f"{oos.split_date:%b %Y}**, then held ({rebalance_label.lower()} rebalancing) from "
            f"**{oos.split_date:%b %Y} – {oos.test.index[-1]:%b %Y}**, data they never saw. "
            "If a strategy's Sharpe ratio drops sharply in the second half, its first-half "
            "result was partly luck: the optimiser fitted the past."
        )
        oos_colors = [BENCHMARK_COLOR, COLORS[0], COLORS[1], COLORS[2], COLORS[4]]
        st.plotly_chart(
            line_chart(oos.values, oos_colors, f"Second half, start = 100 ({base_ccy})"),
            width="stretch",
        )
        summary = oos.summary.copy()
        pct = [c for c in summary.columns if not c.startswith("Sharpe")]
        summary[pct] = summary[pct] * 100
        summary.index.name = "Strategy"
        config = {c: st.column_config.NumberColumn(format="%.1f%%") for c in pct}
        config.update({c: st.column_config.NumberColumn(format="%.2f")
                       for c in summary.columns if c.startswith("Sharpe")})
        st.dataframe(summary, width="stretch", column_config=config)
        with st.expander("Weights chosen on the first half"):
            ow = oos.weights * 100
            ow.index.name = "Holding"
            st.dataframe(
                ow, width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.0f%%") for c in ow.columns},
            )

# --------------------------------------------------------------------------- #
# Tab 5: Benchmark & CAPM
# --------------------------------------------------------------------------- #
with tab_bench:
    st.subheader("Benchmark-relative analysis")
    if bench_series is None:
        st.info(
            "Enter a benchmark ticker in the Portfolio builder tab (e.g. IUSQ.DE for global equities "
            "or SPY for the US) to see how your portfolio and each holding behave relative to it."
        )
    else:
        asset_prices = port_prices.assign(**{"Your portfolio": port})
        stats = an.benchmark_stats(asset_prices, bench_series, rf_rates)
        stats = stats.loc[["Your portfolio", *holdings]]
        mu_b = float(an.average_annual_return(bench_series))
        st.caption(
            f"Measured against **{bench_ticker}** over {pstart:%d %b %Y} → {pend:%d %b %Y}, "
            "using daily returns in excess of the risk-free rate where relevant. "
            + describe_rf(port_prices.index)
        )

        def show_stats(df: pd.DataFrame, pct: list[str], pct0: list[str], num: list[str]) -> None:
            t = df.copy()
            t[pct + pct0] = t[pct + pct0] * 100
            t.index.name = ""
            config = {c: st.column_config.NumberColumn(format="%.1f%%") for c in pct}
            config |= {c: st.column_config.NumberColumn(format="%.0f%%") for c in pct0}
            config |= {c: st.column_config.NumberColumn(format="%.2f") for c in num}
            st.dataframe(t, width="stretch", column_config=config)

        st.markdown("**Market risk (CAPM)**")
        show_stats(
            stats[["Beta", "Alpha (ann.)", "Alpha t-stat", "R²", "Sharpe ratio",
                   "Up capture", "Down capture"]],
            pct=["Alpha (ann.)"], pct0=["Up capture", "Down capture"],
            num=["Beta", "Alpha t-stat", "R²", "Sharpe ratio"],
        )
        st.caption(
            "**Beta** is the sensitivity to the benchmark (1.0 = moves with it). **Alpha** is the annual "
            "return left over after accounting for beta and cash; a **t-stat** below about 2 means it "
            "could easily be luck. **R²** is the share of variance the benchmark explains. "
            "The **Sharpe ratio** is the average return above cash per unit of total volatility. "
            "**Capture** ratios show how much of the benchmark's up and down days the holding keeps: "
            "ideally high up-capture and low down-capture."
        )

        # ---- Security Market Line ------------------------------------------------
        st.subheader("Security Market Line")
        st.caption(
            "Expected return should rise in line with beta. Holdings **above** the line earned more than "
            "their beta justified (positive alpha); holdings **below** it earned less."
        )
        x_max = max(1.2, float(stats["Beta"].max()) * 1.15)
        sml = go.Figure()
        sml.add_trace(go.Scatter(
            x=[0, x_max], y=[rf_port, rf_port + (mu_b - rf_port) * x_max], mode="lines",
            name="Security Market Line", line=dict(color=INK, width=1.25, dash="dash"),
            hovertemplate="Beta %{x:.2f}<br>Return %{y:.1%}<extra>Security Market Line</extra>",
        ))
        sml.add_trace(go.Scatter(
            x=[1], y=[mu_b], mode="markers+text", name=f"Benchmark ({bench_ticker})",
            text=[f" {bench_ticker} "], textposition="bottom right",
            marker=dict(color=BENCHMARK_COLOR, size=12, symbol="square",
                        line=dict(color="white", width=2)),
            hovertemplate="Beta 1.00<br>Return %{y:.1%}" + f"<extra>Benchmark ({bench_ticker})</extra>",
        ))
        for name in stats.index:
            is_port = name == "Your portfolio"
            sml.add_trace(go.Scatter(
                x=[stats.loc[name, "Beta"]], y=[stats.loc[name, "Avg return (ann.)"]],
                mode="markers+text", name=name, text=[f" {name} "], showlegend=False,
                textposition="middle left" if is_port else "top center",
                marker=dict(color=PORTFOLIO_COLOR if is_port else holding_color[name],
                            symbol="circle" if is_port else etf_symbol[name],
                            size=16 if is_port else 11, line=dict(color="white", width=2)),
                customdata=[stats.loc[name, "Alpha (ann.)"]],
                hovertemplate="Beta %{x:.2f}<br>Return %{y:.1%}<br>Alpha %{customdata:+.1%}"
                              + f"<extra>{name}</extra>",
            ))
        base_layout(
            sml, 460,
            xaxis=dict(title=f"Beta vs {bench_ticker}", range=[min(0, stats["Beta"].min() * 1.1) - 0.1, x_max],
                       gridcolor=GRID, zeroline=False),
            yaxis=dict(title="Average annual return (historical)", tickformat=".0%",
                       gridcolor=GRID, zeroline=False),
        )
        st.plotly_chart(sml, width="stretch")

        # ---- Characteristic line -------------------------------------------------
        st.subheader("Characteristic line")
        pick = st.selectbox("Show the regression for", list(stats.index))
        ex = an.excess_returns(asset_prices.assign(**{an.BENCH_COL: bench_series}), rf_rates) * 100
        xs, ys = ex[an.BENCH_COL], ex[pick]
        slope, intercept = np.polyfit(xs, ys, 1)
        line_x = np.array([xs.min(), xs.max()])
        color = PORTFOLIO_COLOR if pick == "Your portfolio" else holding_color[pick]
        cl = go.Figure()
        cl.add_trace(go.Scattergl(
            x=xs, y=ys, mode="markers", name="Daily returns",
            marker=dict(color=color, size=5, opacity=0.35),
            hovertemplate=f"{bench_ticker} %{{x:.2f}}%<br>{pick} %{{y:.2f}}%<extra></extra>",
        ))
        cl.add_trace(go.Scatter(
            x=line_x, y=intercept + slope * line_x, mode="lines",
            name=f"Fit: beta {slope:.2f}", line=dict(color=INK, width=2),
        ))
        base_layout(
            cl, 420,
            xaxis=dict(title=f"{bench_ticker} daily excess return (%)", gridcolor=GRID, zeroline=True,
                       zerolinecolor="rgba(128,128,128,.5)"),
            yaxis=dict(title=f"{pick} daily excess return (%)", gridcolor=GRID, zeroline=True,
                       zerolinecolor="rgba(128,128,128,.5)"),
        )
        st.plotly_chart(cl, width="stretch")
        st.caption(
            f"Each dot is one day. The slope of the line is beta ({slope:.2f}); the intercept is the "
            f"average daily alpha ({intercept:.3f}%). The tighter the dots hug the line, the higher the R² "
            f"({stats.loc[pick, 'R²']:.2f}) and the more of the holding's risk is market risk."
        )
