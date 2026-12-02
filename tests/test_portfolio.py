import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from portfolio import holdings_table, risk_metrics, simulate_sip, xirr  # noqa: E402


def test_xirr_matches_closed_form():
    # 1000 out, 1100 back exactly one year later -> 10%
    rate = xirr([(datetime(2025, 1, 1), -1000), (datetime(2026, 1, 1), 1100)])
    assert rate == pytest.approx(0.10, abs=1e-6)


def test_xirr_returns_none_without_sign_change():
    assert xirr([(datetime(2024, 1, 1), -1000), (datetime(2024, 6, 1), -50)]) is None
    assert xirr([(datetime(2024, 1, 1), -1000)]) is None


def test_xirr_handles_a_loss():
    rate = xirr([(datetime(2025, 1, 1), -1000), (datetime(2026, 1, 1), 800)])
    assert rate == pytest.approx(-0.20, abs=1e-6)


def make_navs():
    idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-02-01", "2024-02-02", "2024-03-01"])
    return pd.DataFrame({"A": [10, 10, 20, 20, 20], "B": [100, 100, 100, 50, 50]}, index=idx, dtype=float)


def test_sip_buys_on_first_trading_day_of_each_month():
    sim = simulate_sip(make_navs(), 100)
    assert list(sim.sip_dates.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-02-01", "2024-03-01"]
    assert sim.invested["Total"].iloc[-1] == 600  # 3 months x 2 funds x 100


def test_sip_units_and_value():
    sim = simulate_sip(make_navs(), 100)
    # Fund A: 10 units (Jan @10) + 5 (Feb @20) + 5 (Mar @20) = 20 units @ 20
    assert sim.value["A"].iloc[-1] == pytest.approx(400)
    # Fund B: 1 + 1 + 2 = 4 units @ 50
    assert sim.value["B"].iloc[-1] == pytest.approx(200)
    assert sim.value["Total"].iloc[-1] == pytest.approx(600)


def test_holdings_weights_sum_to_100():
    table = holdings_table(simulate_sip(make_navs(), 100))
    assert table["weight"].sum() == pytest.approx(100)


def test_flat_navs_give_zero_risk_and_no_deposit_gains():
    idx = pd.bdate_range("2024-01-01", periods=120)
    navs = pd.DataFrame({"A": 10.0, "B": 20.0}, index=idx)
    m = risk_metrics(simulate_sip(navs, 100), 0.07)
    assert m.volatility == pytest.approx(0, abs=1e-12)
    assert m.max_drawdown == pytest.approx(0, abs=1e-12)
    assert m.annualised_return == pytest.approx(0, abs=1e-12)  # deposits are not returns


def test_real_data_regression():
    csv = Path(__file__).resolve().parents[1] / "mutual_fund_nav_history.csv"
    navs = pd.read_csv(csv, parse_dates=["date"], index_col="date")
    sim = simulate_sip(navs, 100)
    m = risk_metrics(sim, 0.07)
    assert sim.value["Total"].iloc[-1] == pytest.approx(13027.82, abs=0.01)
    assert m.volatility == pytest.approx(0.1016, abs=1e-4)
    assert m.max_drawdown == pytest.approx(-0.1071, abs=1e-4)
    assert m.xirr == pytest.approx(0.132, abs=1e-3)


# ---- fund-selection analytics ----
from portfolio import (  # noqa: E402
    build_scenarios, correlation_matrix, days_stale, diversification_ratio,
    fund_stats, risk_contribution, validate_navs, weight_drift,
)


def random_navs(seed=0, n=300):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    rets = rng.normal(0.0004, [0.012, 0.006, 0.01], size=(n, 3))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=["Nippon India Large Cap", "Axis Gold", "Axis Short Duration"])


def test_risk_contribution_sums_to_100():
    navs = random_navs()
    w = pd.Series([50.0, 30.0, 20.0], index=navs.columns)
    rc = risk_contribution(navs, w)
    assert rc["risk_share"].sum() == pytest.approx(100)
    assert rc["weight"].sum() == pytest.approx(100)


def test_diversification_ratio_is_one_for_a_single_fund_and_above_one_for_a_mix():
    navs = random_navs()
    assert diversification_ratio(navs, pd.Series([1.0], index=[navs.columns[0]])) == pytest.approx(1)
    assert diversification_ratio(navs, pd.Series(1.0, index=navs.columns)) > 1


def test_correlation_matrix_is_symmetric_with_unit_diagonal():
    c = correlation_matrix(random_navs())
    assert np.allclose(c, c.T) and np.allclose(np.diag(c), 1)


def test_weight_drift_rows_sum_to_100():
    d = weight_drift(simulate_sip(random_navs(), 100))
    assert np.allclose(d.sum(axis=1), 100)


def test_fund_stats_cagr_for_a_doubling_fund():
    idx = pd.to_datetime(["2024-01-01", "2025-01-01"])
    navs = pd.DataFrame({"X": [100.0, 200.0]}, index=idx)
    assert fund_stats(navs, 0.0).loc["X", "cagr"] == pytest.approx(1.0, abs=0.01)


def test_scenarios_start_with_the_selected_mix_and_include_benchmark():
    navs = random_navs()
    bench = navs.iloc[:, 0] * 1.01
    sc = build_scenarios(navs, 100, 0.07, bench, "Index")
    assert sc[0].name == "Selected mix" and sc[-1].name == "Index"
    assert [s.name for s in sc].count("Equity only") == 1


def test_validate_navs_drops_bad_rows_and_days_stale():
    idx = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-03", "2024-01-04"])
    raw = pd.DataFrame({"A": [10.0, 0.0, 11.0, 12.0]}, index=idx)
    clean = validate_navs(raw)
    assert clean.index.is_unique and (clean > 0).all().all()
    assert days_stale(clean, datetime(2024, 1, 10)) == 6
