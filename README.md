# SIP portfolio dashboard

Tracks a monthly SIP across five mutual funds: current value, XIRR, risk metrics and a per-fund breakdown, with a daily email briefing.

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
python mf_data_ingestion.py      # fetch the latest NAVs
streamlit run app.py
pytest
```

## Daily email
Credentials are read from the environment, never from the code. Copy `.env.example` to `.env` and fill it in (use a Google App Password).
```
python daily_report.py --preview   # writes report_preview.html, sends nothing
python daily_report.py             # refreshes data and sends
```
