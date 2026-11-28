# ETF Comparison Tool

An interactive web app for comparing exchange-traded funds and building a portfolio from them,
written in Python with Streamlit.

<!-- After deploying, replace with your live link:  **Live app:** https://your-app.streamlit.app -->
<!-- Add a screenshot:  ![App screenshot](docs/screenshot.png) -->

## What it does

Enter 2–10 ETFs as tickers or ISINs (e.g. `SPY, EFA, AGG`, `VWCE, SWDA` or `IE00BK5BQT80`), choose a period (1Y, 3Y, 5Y, Max),
a base currency and optionally your own risk-free rate. The app then shows:

| Tab | Contents |
|---|---|
| **Performance** | All ETFs indexed to 100 at the start date, plus total return, annualised return, annualised volatility, Sharpe ratio and maximum drawdown |
| **Correlation** | Correlation matrix of daily returns, to judge diversification |
| **Portfolio builder** | The same ETFs, including bond ETFs. Set weights or use a preset (equal weight, minimum volatility, maximum Sharpe/tangency, risk parity, maximum diversification, or tangency portfolio + cash at a target volatility), hold part in cash, choose a rebalancing frequency and compare with a benchmark. Includes an efficient frontier with the Capital Market Line, each holding's share of portfolio risk, an allocation transition map and an out-of-sample test |
| **Benchmark & CAPM** | Beta, Jensen's alpha with t-statistic, R², Sharpe ratio and up/down capture against the chosen benchmark; a Security Market Line chart and a characteristic-line regression plot |
| **Methodology** | How every number is calculated |

## Methodology highlights

- **European ETFs:** tickers typed without an exchange suffix are looked up in the US and then on the
  main European exchanges (preferred one first); ISINs are resolved with Yahoo's search; a built-in search
  finds listings by fund name.
- **Adjusted prices:** split- and dividend-adjusted closes, so returns are total returns.
- **Currency conversion:** every ETF is converted to the chosen base currency with daily FX rates
  (London prices quoted in pence are converted to pounds first).
- **Like-for-like dates:** ETFs are compared only over dates when all of them have prices, starting
  at the youngest fund's launch if needed.
- **Rebalancing simulation:** holdings drift with performance and are reset to target weights at
  each month, quarter or year end (or never, for buy-and-hold).
- **Real risk-free rate:** Sharpe ratios use the average cash rate of the base currency over the period
  (€STR from the European Central Bank for EUR, US T-bills from Yahoo Finance, SONIA or OECD call
  money rates from FRED).
- **Efficient frontier:** Markowitz mean-variance optimisation (SciPy SLSQP), long-only and fully invested,
  with the Capital Market Line and an allocation transition map.
- **Capital Market Line:** tangent to the frontier at the maximum-Sharpe portfolio; a preset places the
  portfolio on the line by mixing the tangency portfolio with cash.
- **CAPM analytics:** regression of daily excess returns on the benchmark's for beta and alpha, plus
  capture ratios.
- **Consistent Sharpe ratio:** average excess return ÷ volatility everywhere, the same quantity the
  optimiser maximises.
- **Weight limits:** optional minimum and maximum weight per ETF for the optimised portfolios and the
  frontier, so the optimiser can't drop most ETFs or concentrate in one or two.
- **CAPM-implied expected returns:** an alternative to noisy historical averages: risk-free rate +
  beta × an assumed market risk premium, which gives more stable, diversified allocations.
- **Risk-based portfolios:** risk parity (equal risk contribution) and maximum diversification.
- **Out-of-sample test:** weights are optimised on the first half of the period and evaluated on the
  second half, to show how much of an optimiser's edge survives on unseen data.
- **Data checks:** warnings for holdings with implausible data (e.g. a wrong ticker) or that are not ETFs.
- **Robust data access:** downloads are cached and retried automatically if Yahoo Finance rate-limits.

## Run it locally

Requires Python 3.10+.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Run the tests

```bash
pip install pytest
pytest
```

## Project structure

```
app.py               Streamlit interface: inputs, tabs, charts and tables
analytics.py         Data download (prices, FX, cash rates), metrics, portfolio simulation, optimisation
tests/               Unit tests for the calculations in analytics.py
requirements.txt     Python libraries the app needs
.streamlit/          Theme settings
```

## Limitations

- Historical data only; past performance does not predict future results.
- Optimised weights are very sensitive to historical returns; see the out-of-sample test.
- Trading costs, taxes and bid-ask spreads are ignored in the portfolio simulation.
- Data comes from Yahoo Finance via the unofficial `yfinance` library and can occasionally be
  incomplete or rate-limited.

*For information and educational purposes only. Not investment advice.*

## Tech stack

Python · Streamlit · pandas · NumPy · SciPy · Plotly · yfinance · FRED
