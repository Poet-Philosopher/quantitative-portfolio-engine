# SIP portfolio dashboard

A report on how a five-fund SIP selection performs, and why. Three tabs:

- **Performance**: value against cash invested, XIRR, volatility, drawdown, Sharpe, holdings.
- **Fund selection**: the mix against simpler alternatives (equity only, equity + gold, without small cap, and an index-fund benchmark when its data exists), the fall from peak, each fund's role and risk, share of money against share of risk, correlations and weight drift.
- **Method**: data, assumptions, definitions, limits, and a Refresh button.

The app shows a notice when the NAV file is more than 7 days old.

## Layout
| File | Role |
|---|---|
| `mf_data_ingestion.py` | Downloads NAV history from AMFI through `mftool` and updates `mutual_fund_nav_history.csv` incrementally |
| `portfolio.py` | The maths: vectorised SIP simulation, XIRR (bracketed root finder), time-weighted volatility, Sharpe and drawdown |
| `app.py`, `style.css`, `.streamlit/config.toml` | Streamlit dashboard and its theme |
| `daily_report.py` | Emails momentum signals and large-cap headlines |
| `tests/` | `pytest` checks, including a regression on the real data |

## Method
- The simulation buys the same rupee amount in every fund on the first trading day of each month, at that day's NAV. Amount and risk-free rate are adjustable under **Assumptions**.
- XIRR solves for the rate that zeroes the net present value of dated cash flows, using Excel's 365-day year.
- Volatility, Sharpe and drawdown use time-weighted returns, so monthly deposits are never counted as gains. Volatility is annualised with 252 trading days.

## Run
```
pip install -r requirements.txt
python mf_data_ingestion.py      # fetch the latest NAVs and the benchmark index fund (or press Refresh in the app)
streamlit run app.py
pytest
```

## Daily email
Credentials are read from the environment, never from the code. Copy `.env.example` to `.env` and fill it in (use a Google App Password).
```
python daily_report.py --preview   # writes report_preview.html, sends nothing
python daily_report.py             # refreshes data and sends
```
