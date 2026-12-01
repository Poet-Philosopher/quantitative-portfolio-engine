"""Portfolio maths for the SIP dashboard: no Streamlit imports, so it can be tested on its own."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import brentq

TRADING_DAYS = 252
DAYS_IN_YEAR = 365.0  # same day count as Excel's XIRR


def xirr(cashflows: list[tuple[datetime, float]]) -> float | None:
    """Annualised internal rate of return for dated cash flows.

    Uses a bracketed root finder, so it either returns a root or None. The old Newton
    solver could wander to nonsense or raise on awkward flows.
    """
    flows = sorted(cashflows, key=lambda cf: cf[0])
    if len(flows) < 2:
        return None
    amounts = np.array([amount for _, amount in flows], dtype=float)
    if not (amounts.min() < 0 < amounts.max()):
        return None
    d0 = flows[0][0]
    years = np.array([(d - d0).days / DAYS_IN_YEAR for d, _ in flows])

    def npv(rate: float) -> float:
        return float(np.sum(amounts / (1.0 + rate) ** years))

    lo, hi = -0.99, 10.0
    if npv(lo) * npv(hi) > 0:
        return None
    return float(brentq(npv, lo, hi, xtol=1e-10))


@dataclass(frozen=True)
class SipResult:
    value: pd.DataFrame      # market value per fund, plus Total
    invested: pd.DataFrame   # cumulative cash put in per fund, plus Total
    sip_dates: pd.DatetimeIndex


def simulate_sip(navs: pd.DataFrame, amount_per_fund: float = 100.0) -> SipResult:
    """Buy `amount_per_fund` of every fund on the first trading day of each month.

    Vectorised: one cumulative sum per fund instead of a Python loop with .loc writes.
    """
    navs = navs.sort_index()
    month = navs.index.to_period("M")
    sip_day = np.asarray(~month.duplicated())[:, None]  # first row of each month
    sip_dates = navs.index[sip_day[:, 0]]

    units = (np.where(sip_day, amount_per_fund / navs, 0.0)).cumsum(axis=0)
    units = pd.DataFrame(units, index=navs.index, columns=navs.columns)
    cash = np.where(sip_day, amount_per_fund, 0.0).cumsum(axis=0)  # one column, same for each fund
    invested = pd.DataFrame(
        np.repeat(cash, navs.shape[1], axis=1), index=navs.index, columns=navs.columns
    )

    value = units * navs
    value["Total"] = value.sum(axis=1)
    invested["Total"] = invested.sum(axis=1)
    return SipResult(value=value, invested=invested, sip_dates=sip_dates)


@dataclass(frozen=True)
class RiskMetrics:
    xirr: float | None
    volatility: float
    sharpe: float
    max_drawdown: float
    annualised_return: float
    drawdown: pd.Series


def risk_metrics(sim: SipResult, risk_free_rate: float = 0.07) -> RiskMetrics:
    """Time-weighted risk figures, so deposits are never counted as gains."""
    total = sim.value["Total"]
    flows = sim.invested["Total"].diff().fillna(0.0)
    prev = total.shift(1)
    returns = ((total - flows) / prev - 1).where(prev > 0).dropna()

    volatility = float(returns.std() * np.sqrt(TRADING_DAYS))
    annualised = float((1 + returns).prod() ** (TRADING_DAYS / len(returns)) - 1)
    sharpe = (annualised - risk_free_rate) / volatility if volatility > 0 else float("nan")

    index = (1 + returns).cumprod()
    drawdown = index / index.cummax() - 1

    deposit = sim.invested["Total"].diff().fillna(sim.invested["Total"])
    deposits = [(d, -float(deposit.loc[d])) for d in sim.sip_dates]
    deposits.append((total.index[-1], float(total.iloc[-1])))

    return RiskMetrics(
        xirr=xirr(deposits),
        volatility=volatility,
        sharpe=sharpe,
        max_drawdown=float(drawdown.min()),
        annualised_return=annualised,
        drawdown=drawdown,
    )


def holdings_table(sim: SipResult) -> pd.DataFrame:
    """One row per fund: invested, current value, gain and share of the portfolio."""
    funds = [c for c in sim.value.columns if c != "Total"]
    latest_value = sim.value.iloc[-1][funds]
    latest_invested = sim.invested.iloc[-1][funds]
    table = pd.DataFrame(
        {
            "invested": latest_invested,
            "value": latest_value,
            "gain": latest_value - latest_invested,
            "gain_pct": (latest_value / latest_invested - 1) * 100,
            "weight": latest_value / latest_value.sum() * 100,
        }
    )
    return table.sort_values("value", ascending=False)
