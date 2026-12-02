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


# ---------------------------------------------------------------------------
# Fund-selection analytics
# ---------------------------------------------------------------------------

# What each fund is there to do. Unknown funds fall back to ("Other", "other").
ROLES: dict[str, tuple[str, str]] = {
    "Nippon India Large Cap": ("Core growth", "equity"),
    "Bandhan Small Cap": ("High growth", "equity"),
    "Axis Gold": ("Hedge", "gold"),
    "Axis Short Duration": ("Stability", "debt"),
    "WhiteOak Capital Arbitrage": ("Low-risk parking", "arbitrage"),
}


def role_of(fund: str) -> tuple[str, str]:
    return ROLES.get(fund, ("Other", "other"))


def validate_navs(navs: pd.DataFrame) -> pd.DataFrame:
    """Sorted, de-duplicated, forward-filled, with non-positive NAVs treated as missing."""
    out = navs.sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out = out.where(out > 0).ffill().dropna()
    return out


def days_stale(navs: pd.DataFrame, today: datetime | None = None) -> int:
    today = today or datetime.today()
    return max((pd.Timestamp(today).normalize() - navs.index[-1]).days, 0)


def fund_stats(navs: pd.DataFrame, risk_free_rate: float = 0.07) -> pd.DataFrame:
    """Stand-alone risk and return of each fund, as if bought as a lump sum on day one."""
    returns = navs.pct_change().dropna()
    years = (navs.index[-1] - navs.index[0]).days / DAYS_IN_YEAR
    cagr = (navs.iloc[-1] / navs.iloc[0]) ** (1 / years) - 1
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    mdd = (navs / navs.cummax() - 1).min()
    rf_daily = risk_free_rate / TRADING_DAYS
    downside = np.sqrt((np.minimum(returns - rf_daily, 0) ** 2).mean()) * np.sqrt(TRADING_DAYS)
    out = pd.DataFrame(
        {
            "role": [role_of(f)[0] for f in navs.columns],
            "cagr": cagr,
            "volatility": vol,
            "max_drawdown": mdd,
            "sharpe": (cagr - risk_free_rate) / vol,
            "sortino": (cagr - risk_free_rate) / downside,
        }
    )
    out.index = navs.columns
    return out


def correlation_matrix(navs: pd.DataFrame) -> pd.DataFrame:
    return navs.pct_change().dropna().corr()


def risk_contribution(navs: pd.DataFrame, weights: pd.Series) -> pd.DataFrame:
    """Each fund's weight and its share of portfolio variance (they sum to 100 each)."""
    cols = list(weights.index)
    w = (weights / weights.sum()).to_numpy()
    cov = navs[cols].pct_change().dropna().cov().to_numpy() * TRADING_DAYS
    port_var = float(w @ cov @ w)
    share = w * (cov @ w) / port_var if port_var > 0 else np.zeros_like(w)
    return pd.DataFrame({"weight": w * 100, "risk_share": share * 100}, index=cols)


def diversification_ratio(navs: pd.DataFrame, weights: pd.Series) -> float:
    """Weighted average stand-alone volatility divided by portfolio volatility (>1 = diversification works)."""
    cols = list(weights.index)
    w = (weights / weights.sum()).to_numpy()
    cov = navs[cols].pct_change().dropna().cov().to_numpy() * TRADING_DAYS
    return float((w @ np.sqrt(np.diag(cov))) / np.sqrt(w @ cov @ w))


@dataclass(frozen=True)
class Scenario:
    name: str
    funds: list[str]
    sim: SipResult
    risk: RiskMetrics

    @property
    def gain_pct(self) -> float:
        return float(self.sim.value["Total"].iloc[-1] / self.sim.invested["Total"].iloc[-1] - 1) * 100


def build_scenarios(
    navs: pd.DataFrame, amount_per_fund: float, risk_free_rate: float,
    benchmark: pd.Series | None = None, benchmark_name: str = "Benchmark index fund",
) -> list[Scenario]:
    """The chosen mix against simpler alternatives, all on the same SIP rules.

    Alternatives are built from the same funds, so any difference comes from the selection.
    A benchmark, when supplied, receives the mix's total monthly cash in one fund.
    """
    cats = {f: role_of(f)[1] for f in navs.columns}

    def pick(*wanted: str) -> list[str]:
        return [f for f in navs.columns if cats[f] in wanted]

    plans = [("Selected mix", list(navs.columns))]
    for name, wanted in [
        ("Equity only", ("equity",)),
        ("Equity + gold", ("equity", "gold")),
        ("Without small cap", None),
    ]:
        funds = pick(*wanted) if wanted else [f for f in navs.columns if "small" not in f.lower()]
        if funds and set(funds) != set(navs.columns):
            plans.append((name, funds))

    out = []
    for name, funds in plans:
        sim = simulate_sip(navs[funds], amount_per_fund)
        out.append(Scenario(name, funds, sim, risk_metrics(sim, risk_free_rate)))

    if benchmark is not None:
        b = benchmark.reindex(navs.index).ffill().dropna()
        if len(b) > 50:
            sim = simulate_sip(b.to_frame(benchmark_name), amount_per_fund * navs.shape[1])
            out.append(Scenario(benchmark_name, [benchmark_name], sim, risk_metrics(sim, risk_free_rate)))
    return out


def weight_drift(sim: SipResult) -> pd.DataFrame:
    """Each fund's share of portfolio value over time, in percent."""
    funds = [c for c in sim.value.columns if c != "Total"]
    return sim.value[funds].div(sim.value["Total"], axis=0) * 100


def trailing_flat_start(series: pd.Series, min_days: int = 10) -> pd.Timestamp | None:
    """Date the final unchanged stretch begins, if it is at least `min_days` rows long.

    A live fund's NAV changes almost every trading day, so a long unchanged tail means the
    value was carried forward over missing data rather than published.
    """
    s = series.dropna()
    if len(s) < min_days:
        return None
    unchanged = (s == s.iloc[-1]).to_numpy()[::-1]
    run = int(np.argmin(unchanged)) if not unchanged.all() else len(unchanged)
    return s.index[len(s) - run] if run >= min_days else None


def flat_tails(navs: pd.DataFrame, min_days: int = 10) -> dict[str, pd.Timestamp]:
    """Funds whose NAV has not moved for `min_days` rows or more, with the date it stopped."""
    out = {}
    for fund in navs.columns:
        start = trailing_flat_start(navs[fund], min_days)
        if start is not None:
            out[fund] = start
    return out
