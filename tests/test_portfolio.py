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


# ---- ingestion: scheme matching ----
def test_scheme_match_picks_direct_growth_from_the_full_list():
    import mf_data_ingestion as ing

    class FakeMf:
        def get_scheme_codes(self):
            names = {str(i): f"Axis Gold Fund - Regular Plan - Growth {i}" for i in range(30)}
            names["500"] = "Axis Gold Fund - Direct Plan - IDCW Option"
            names["999"] = "Axis Gold Fund - Direct Plan - Growth Option"
            names["777"] = "Axis Silver Fund - Direct Plan - Growth Option"
            return names

    code, name = ing.find_best_scheme_code(FakeMf(), "Axis Gold")
    assert code == "999" and "Direct" in name and "Gold" in name


def test_scheme_match_returns_none_when_nothing_fits():
    import mf_data_ingestion as ing

    class FakeMf:
        def get_scheme_codes(self):
            return {"1": "Other Fund - Regular Plan - Growth"}

    assert ing.find_best_scheme_code(FakeMf(), "Axis Gold") is None


def test_scheme_match_looks_up_full_names_when_the_list_drops_plan_labels():
    import mf_data_ingestion as ing

    class FakeMf:
        looked_up = []

        def get_scheme_codes(self):  # AMFI now repeats the bare fund name for every variant
            return {"1": "Axis Gold Fund", "2": "Axis Gold Fund", "3": "Axis Gold Fund", "4": "Axis Gold Fund",
                    "5": "Axis Gold ETF"}

        def get_scheme_details(self, code):
            FakeMf.looked_up.append(code)
            full = {"1": "Axis Gold Fund - Regular Plan - Growth Option",
                    "2": "Axis Gold Fund - Regular Plan - IDCW Option",
                    "3": "Axis Gold Fund - Direct Plan - IDCW Option",
                    "4": "Axis Gold Fund - Direct Plan - Growth Option",
                    "5": "Axis Gold ETF"}
            return {"scheme_name": full[code]}

    code, name = ing.find_best_scheme_code(FakeMf(), "Axis Gold")
    assert code == "4" and "Direct" in name and "Growth" in name


def test_alias_finds_a_renamed_fund_and_keeps_the_original_label(tmp_path, monkeypatch):
    import mf_data_ingestion as ing

    monkeypatch.setattr(ing, "SCHEME_CACHE_PATH", str(tmp_path / "scheme_codes.json"))

    class FakeMf:
        def get_scheme_codes(self):
            return {"7": "Axis Short Term Fund - Direct Plan - Growth Option",
                    "8": "Axis Short Term Fund - Regular Plan - Growth Option"}

        def get_scheme_details(self, code):
            return None

    resolved = ing.setup_scheme_codes(FakeMf(), ["Axis Short Duration"])
    assert resolved["Axis Short Duration"]["code"] == "7"


def test_nav_matches_and_lagging_funds():
    import mf_data_ingestion as ing

    assert ing.nav_matches(36.139, 36.1391) and not ing.nav_matches(36.139, 44.5)
    idx = pd.date_range("2026-07-01", periods=60)
    df = pd.DataFrame({"A": 1.0, "B": 1.0}, index=idx)
    df.loc[idx[30:], "B"] = np.nan
    assert list(ing.find_lagging_funds(df)) == ["B"]


def test_trailing_flat_start_finds_carried_forward_tail():
    from portfolio import flat_tails, trailing_flat_start

    idx = pd.bdate_range("2026-01-01", periods=40)
    s = pd.Series(np.linspace(30, 36, 40), index=idx)
    s.iloc[25:] = s.iloc[25]  # carried forward from row 25
    assert trailing_flat_start(s) == idx[25]
    assert trailing_flat_start(pd.Series(np.linspace(30, 36, 40), index=idx)) is None
    assert list(flat_tails(pd.DataFrame({"A": s, "B": np.linspace(1, 2, 40)}, index=idx))) == ["A"]


def test_merge_nav_prefers_new_values_and_keeps_column_order():
    import mf_data_ingestion as ing

    idx = pd.bdate_range("2026-07-27", periods=4)
    old = pd.DataFrame({"Z": [1.0, 2.0, 2.0, 2.0], "A": [5.0, 6.0, 7.0, 8.0]}, index=idx)
    new = pd.DataFrame({"Z": [2.0, 3.0, 4.0]}, index=idx[1:])  # repaired stretch for Z only
    out = ing.merge_nav(old, new)
    assert list(out.columns) == ["Z", "A"]
    assert out["Z"].tolist() == [1.0, 2.0, 3.0, 4.0]
    assert out["A"].tolist() == [5.0, 6.0, 7.0, 8.0]  # A untouched


def test_build_nav_dataframe_repairs_a_flat_lined_fund_end_to_end(tmp_path, monkeypatch):
    import mf_data_ingestion as ing

    idx = pd.bdate_range("2026-06-01", periods=60)
    saved = pd.DataFrame({"Gold": np.linspace(40, 45, 60), "Short": np.linspace(35, 36, 60)}, index=idx)
    saved.loc[idx[40]:, "Short"] = saved["Short"].iloc[40]  # carried forward since row 40
    csv = tmp_path / "navs.csv"
    saved.to_csv(csv, index_label="date")
    real_short = pd.Series(np.linspace(35, 37, 60), index=idx)

    class FakeMf:
        def get_scheme_codes(self):
            return {"1": "Gold Fund - Direct Plan - Growth Option", "2": "Short Fund - Direct Plan - Growth Option"}

        def get_scheme_historical_nav_for_dates(self, code, start, end):
            s = saved["Gold"] if code == "1" else real_short
            lo, hi = pd.to_datetime(start, format="%d-%m-%Y"), pd.to_datetime(end, format="%d-%m-%Y")
            rows = [{"date": d.strftime("%d-%m-%Y"), "nav": str(v)} for d, v in s.items() if lo <= d <= hi]
            return {"data": rows}

    monkeypatch.setattr(ing, "Mftool", FakeMf)
    monkeypatch.setattr(ing, "SCHEME_CACHE_PATH", str(tmp_path / "codes.json"))
    monkeypatch.setattr(ing.time, "sleep", lambda s: None)
    out = ing.build_nav_dataframe(["Gold", "Short"], str(csv))
    assert list(out.columns) == ["Gold", "Short"]
    assert out["Short"].iloc[-1] == pytest.approx(real_short.iloc[-1])  # repaired, no longer flat
    assert out["Gold"].iloc[10] == pytest.approx(saved["Gold"].iloc[10])  # untouched


def test_trailing_flat_start_finds_a_forward_filled_tail():
    import mf_data_ingestion as ing

    idx = pd.bdate_range("2026-07-01", periods=40)
    s = pd.Series(np.linspace(30, 36, 40), index=idx)
    s.iloc[20:] = s.iloc[19]  # carried forward after day 19
    assert ing.trailing_flat_start(s) == idx[19]  # the run starts at the last real value
    assert ing.trailing_flat_start(pd.Series(np.linspace(30, 36, 40), index=idx)) is None
