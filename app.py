from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio import (
    build_scenarios, correlation_matrix, days_stale, diversification_ratio, flat_tails, fund_stats,
    holdings_table, risk_contribution, risk_metrics, role_of, simulate_sip, validate_navs,
    weight_drift,
)

HERE = Path(__file__).parent
CSV_PATH = HERE / "mutual_fund_nav_history.csv"
BENCH_PATH = HERE / "benchmark_nav_history.csv"

INK, INK_3, LINE, ACCENT, NEG = "#18181B", "#71717A", "rgba(24,24,27,0.09)", "#0F6B5A", "#A4372E"
MONO = "IBM Plex Mono, ui-monospace, monospace"

st.set_page_config(page_title="SIP fund selection", page_icon=None, layout="wide")
st.html(f"<style>{(HERE / 'style.css').read_text()}</style>")


# ---------- formatting ----------
def inr(value: float, decimals: int = 0) -> str:
    """Indian digit grouping: 1,30,278 rather than 130,278."""
    sign = "-" if value < 0 else ""
    whole, _, frac = f"{abs(value):.{decimals}f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    body = ",".join(groups + [tail]) if groups else tail
    return f"{sign}₹{body}" + (f".{frac}" if frac else "")


def pct(value: float, signed: bool = False) -> str:
    return f"{value:+.2f}%" if signed else f"{value:.2f}%"


def tone(value: float) -> str:
    return "pos" if value >= 0 else "neg"


SHORT = {"Axis Gold": "Gold", "Axis Short Duration": "Short duration", "WhiteOak Capital Arbitrage": "Arbitrage",
         "Nippon India Large Cap": "Large cap", "Bandhan Small Cap": "Small cap"}


def short(fund: str) -> str:
    return SHORT.get(fund, fund)


def fund_colour(fund: str, order: int) -> str:
    kind = role_of(fund)[1]
    if kind == "equity":
        return ["#0F6B5A", "#6FB3A3"][order % 2]
    return {"gold": "#B8923A", "debt": "#52525B", "arbitrage": "#A1A1AA"}.get(kind, "#D4D4D8")


def base_layout(height: int) -> dict:
    return dict(
        height=height, margin=dict(l=0, r=0, t=8, b=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO, size=12, color=INK_3),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(color=INK, size=12)),
        legend=dict(orientation="h", x=0, y=1.12, xanchor="left", font=dict(size=12)),
    )


def table(headers: list[str], rows: list[list[str]], *, selected: int | None = None,
          hide_on_small: tuple[int, ...] = ()) -> str:
    """Small HTML table. Cell strings are trusted HTML; callers escape user data."""
    def cls(i: int) -> str:
        return ' class="hide-sm"' if i in hide_on_small else ""

    head = "".join(f"<th{cls(i)}>{h}</th>" for i, h in enumerate(headers))
    body = "".join(
        f'<tr{" class=sel" if r == selected else ""}>'
        + "".join(f"<td{cls(i)}>{c}</td>" for i, c in enumerate(row)) + "</tr>"
        for r, row in enumerate(rows)
    )
    return f'<table class="hold"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def bar(value: float, scale: float, colour: str = "var(--accent)") -> str:
    width = max(0.0, value) / scale * 100 if scale else 0
    return (f'<div class="bar"><i><b style="width:{width:.1f}%;background:{colour}"></b></i>'
            f'<span>{value:.1f}%</span></div>')


# ---------- data ----------
@st.cache_data
def load_navs(path: str, mtime: float) -> pd.DataFrame:
    """`mtime` is part of the cache key, so a refreshed CSV is picked up without a restart."""
    return validate_navs(pd.read_csv(path, parse_dates=["date"], index_col="date"))


@st.cache_data
def load_benchmark(path: str, mtime: float) -> pd.Series | None:
    if not Path(path).exists():
        return None
    df = pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index().ffill().dropna()
    return df.iloc[:, 0] if not df.empty else None


if not CSV_PATH.exists():
    st.error(f"`{CSV_PATH.name}` was not found next to app.py. Run `python mf_data_ingestion.py` first.")
    st.stop()

navs = load_navs(str(CSV_PATH), CSV_PATH.stat().st_mtime)
bench = load_benchmark(str(BENCH_PATH), BENCH_PATH.stat().st_mtime if BENCH_PATH.exists() else 0.0)

# ---------- header ----------
as_of, since = navs.index[-1], navs.index[0]
head_l, head_r = st.columns([5, 1], vertical_alignment="center")
with head_r:
    with st.popover("Assumptions", width="stretch"):
        sip_per_fund = st.number_input("Monthly SIP per fund (₹)", 10, 100_000, 100, step=50)
        rf_pct = st.number_input("Risk-free rate (% a year)", 0.0, 15.0, 7.0, step=0.25)
with head_l:
    st.html(
        '<div class="top"><h1>SIP fund selection</h1>'
        f'<span class="asof">NAV as of {as_of:%d %b %Y}</span></div>'
    )

stale = days_stale(navs)
if stale > 7:
    st.html(
        f'<div class="notice">NAV data ends on {as_of:%d %b %Y}, {stale} days ago. '
        "Open the Method tab and choose Refresh, or run <code>python mf_data_ingestion.py</code>.</div>"
    )

flat = flat_tails(navs)
if flat:
    listing = ", ".join(f"{escape(f)} (since {d:%d %b %Y})" for f, d in flat.items())
    st.html(f'<div class="notice">These funds show the same NAV for two weeks or more, which usually means '
            f"missing data: {listing}. Run <code>python mf_data_ingestion.py</code> to repair them.</div>")

# ---------- computation ----------
rf = rf_pct / 100
sim = simulate_sip(navs, float(sip_per_fund))
risk = risk_metrics(sim, rf)
holdings = holdings_table(sim)
scenarios = build_scenarios(navs, float(sip_per_fund), rf, bench, "Nifty 50 index fund")
stats = fund_stats(navs, rf)
contrib = risk_contribution(navs, holdings["value"])
div_ratio = diversification_ratio(navs, holdings["value"])
corr = correlation_matrix(navs)

value = float(sim.value["Total"].iloc[-1])
invested = float(sim.invested["Total"].iloc[-1])
gain = value - invested
gain_pct = gain / invested * 100
months = len(sim.sip_dates)

tab_perf, tab_sel, tab_method = st.tabs(["Performance", "Fund selection", "Method"])

# =====================================================================
# Performance
# =====================================================================
with tab_perf:
    gain_txt = f"+{inr(gain)}" if gain >= 0 else inr(gain)
    st.html(
        f"""
        <section class="hero">
          <div class="label">Value of the SIP today</div>
          <div class="figure">{inr(value)}</div>
          <div class="sub"><span class="{tone(gain)}">{gain_txt} ({pct(gain_pct, True)})</span>
            on {inr(invested)} invested over {months} monthly instalments since {since:%b %Y}</div>
        </section>
        """
    )

    frame = pd.DataFrame({"value": sim.value["Total"], "invested": sim.invested["Total"]})
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frame.index, y=frame["invested"], name="Invested", mode="lines", line_shape="hv",
        line=dict(color="#A1A1AA", width=1.5), hovertemplate="₹%{y:,.0f}<extra>Invested</extra>"))
    fig.add_trace(go.Scatter(
        x=frame.index, y=frame["value"], name="Value", mode="lines",
        line=dict(color=ACCENT, width=2.25), fill="tonexty", fillcolor="rgba(15,107,90,0.08)",
        hovertemplate="₹%{y:,.0f}<extra>Value</extra>"))
    fig.update_layout(
        **base_layout(360),
        xaxis=dict(
            showgrid=False, showline=True, linecolor=LINE, ticks="outside", tickcolor=LINE,
            rangeselector=dict(
                buttons=[dict(count=3, label="3M", step="month", stepmode="backward"),
                         dict(count=6, label="6M", step="month", stepmode="backward"),
                         dict(count=1, label="1Y", step="year", stepmode="backward"),
                         dict(step="all", label="All")],
                x=1, xanchor="right", y=1.12, bgcolor="rgba(0,0,0,0)", activecolor="#E4E4E7",
                font=dict(size=12, color=INK)),
        ),
        yaxis=dict(gridcolor=LINE, zeroline=False, tickprefix="₹", tickformat="~s", side="right"),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    dd_date = risk.drawdown.idxmin()
    xirr_txt = pct(risk.xirr * 100) if risk.xirr is not None else "n/a"
    st.html(
        f"""
        <div class="stats">
          <div class="stat"><div class="k">XIRR</div><div class="v">{xirr_txt}</div>
            <div class="n">annualised, dated cash flows</div></div>
          <div class="stat"><div class="k">Volatility</div><div class="v">{pct(risk.volatility * 100)}</div>
            <div class="n">annualised, time-weighted</div></div>
          <div class="stat"><div class="k">Max drawdown</div><div class="v neg">{pct(risk.max_drawdown * 100)}</div>
            <div class="n">trough {dd_date:%b %Y}</div></div>
          <div class="stat"><div class="k">Sharpe ratio</div><div class="v">{risk.sharpe:.2f}</div>
            <div class="n">vs {rf_pct:.2f}% risk-free</div></div>
          <div class="stat"><div class="k">Diversification</div><div class="v">{div_ratio:.2f}×</div>
            <div class="n">stand-alone risk ÷ portfolio risk</div></div>
        </div>
        """
    )

    max_weight = float(holdings["weight"].max())
    rows = [
        [f'<span class="name">{escape(str(f))}</span>', inr(r.invested), inr(r.value),
         f'<span class="{tone(r.gain_pct)}">{pct(r.gain_pct, True)}</span>',
         bar(r.weight, max_weight)]
        for f, r in holdings.iterrows()
    ]
    st.html('<div class="sec">Holdings</div>' + table(
        ["Fund", "Invested", "Value", "Return", "Weight"], rows, hide_on_small=(1,)))
    st.html(f'<p class="note">Simulated: {inr(float(sip_per_fund))} bought in each fund on the first '
            "trading day of every month, at that day's NAV. Past performance does not predict "
            "future returns.</p>")

# =====================================================================
# Fund selection
# =====================================================================
with tab_sel:
    mix = scenarios[0]
    equity = next((s for s in scenarios if s.name == "Equity only"), None)
    top_fund = holdings["gain"].idxmax()
    top_share = holdings.loc[top_fund, "gain"] / holdings["gain"].sum() * 100 if holdings["gain"].sum() > 0 else 0

    lines = []
    if equity is not None:
        lines.append(
            f"Holding all {navs.shape[1]} funds limited the worst fall to "
            f"<b>{pct(abs(mix.risk.max_drawdown) * 100)}</b> below its peak. Equity alone "
            f"({' and '.join(escape(f) for f in equity.funds)}) fell "
            f"<b>{pct(abs(equity.risk.max_drawdown) * 100)}</b> over the same months."
        )
    if top_share > 40:
        lines.append(f"{escape(str(top_fund))} produced {top_share:.0f}% of the gain, "
                     "so the result leans on one asset.")
    lines.append(f"Diversification ratio {div_ratio:.2f}: the mix is "
                 f"{abs(1 - 1 / div_ratio) * 100:.0f}% {'less' if div_ratio >= 1 else 'more'} volatile than "
                 "its parts weighted together.")
    st.html('<div class="sec first">Does the selection work?</div><p class="verdict">'
            + " ".join(lines) + "</p>")

    # --- scenarios
    def calmar(s) -> str:
        if s.risk.xirr is None or s.risk.max_drawdown == 0:
            return "n/a"
        return f"{s.risk.xirr / abs(s.risk.max_drawdown):.2f}"

    srows = [
        [f'<span class="name">{escape(s.name)}</span>',
         pct(s.risk.xirr * 100) if s.risk.xirr is not None else "n/a",
         pct(s.risk.volatility * 100),
         f'<span class="neg">{pct(s.risk.max_drawdown * 100)}</span>',
         f"{s.risk.sharpe:.2f}", calmar(s)]
        for s in scenarios
    ]
    st.html('<div class="sec">The mix against simpler alternatives</div>' + table(
        ["Portfolio", "XIRR", "Volatility", "Max drawdown", "Sharpe", "XIRR ÷ drawdown"],
        srows, selected=0, hide_on_small=(2,)))
    st.html('<p class="note">Every row uses the same SIP rules and the same funds, so differences come '
            "from which funds are held. The index fund, when present, receives the same total monthly cash "
            "in one scheme.</p>")

    # --- drawdowns
    dfig = go.Figure()
    palette = {"Selected mix": ACCENT, "Equity only": NEG, "Nifty 50 index fund": "#A1A1AA"}
    for s in scenarios:
        if s.name in palette:
            dfig.add_trace(go.Scatter(
                x=s.risk.drawdown.index, y=s.risk.drawdown * 100, name=s.name, mode="lines",
                line=dict(color=palette[s.name], width=2.25 if s.name == "Selected mix" else 1.5),
                hovertemplate="%{y:.1f}%<extra>" + s.name + "</extra>"))
    dfig.update_layout(
        **base_layout(300),
        xaxis=dict(showgrid=False, showline=True, linecolor=LINE, ticks="outside", tickcolor=LINE),
        yaxis=dict(gridcolor=LINE, zeroline=False, ticksuffix="%", side="right"),
    )
    st.html('<div class="sec">Fall from the previous peak</div>')
    st.plotly_chart(dfig, width="stretch", config={"displayModeBar": False})

    # --- fund roles
    order = list(holdings.index)
    frows = []
    for f in order:
        r = stats.loc[f]
        frows.append([
            f'<span class="name">{escape(str(f))}</span>', f'<span class="txt">{escape(r["role"])}</span>',
            f'<span class="{tone(r.cagr)}">{pct(r.cagr * 100, True)}</span>',
            pct(r.volatility * 100), f'<span class="neg">{pct(r.max_drawdown * 100)}</span>',
            f"{r.sharpe:.2f}", f"{r.sortino:.2f}",
        ])
    st.html('<div class="sec">What each fund is there to do</div>' + table(
        ["Fund", "Role", "Return a year", "Volatility", "Max drawdown", "Sharpe", "Sortino"],
        frows, hide_on_small=(3, 6)))
    st.html('<p class="note">Stand-alone figures, as if each fund had been bought in full on the first date. '
            f"The window is only {(as_of - since).days / 365:.1f} years, so treat any single fund's "
            "ranking as provisional.</p>")

    # --- weight vs risk
    rmax = float(max(contrib["weight"].max(), contrib["risk_share"].max()))
    rrows = [
        [f'<span class="name">{escape(str(f))}</span>',
         bar(r.weight, rmax, "#A1A1AA"),
         bar(r.risk_share, rmax) if r.risk_share >= 0 else f'<div class="bar"><span>{r.risk_share:.1f}%</span></div>']
        for f, r in contrib.loc[order].iterrows()
    ]
    st.html('<div class="sec">Where the risk comes from</div>' + table(
        ["Fund", "Share of money", "Share of risk"], rrows))
    st.html('<p class="note">Share of risk is each fund\'s contribution to portfolio variance. '
            "A fund holding far more risk than money is driving the ride; a fund near zero is "
            "a stabiliser.</p>")

    # --- correlation + weight drift
    c1, c2 = st.columns(2)
    with c1:
        st.html('<div class="sec">How the funds move together</div>')
        names = [short(c) for c in corr.columns]
        z = corr.to_numpy()
        hfig = go.Figure(go.Heatmap(
            z=z, x=names, y=names, zmin=-1, zmax=1, showscale=False, xgap=2, ygap=2,
            colorscale=[[0, "#D9A39D"], [0.5, "#FAFAF9"], [1, ACCENT]],
            hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
        for i in range(len(names)):
            for j in range(len(names)):
                v = z[i, j]
                hfig.add_annotation(x=names[j], y=names[i], text=f"{v:.2f}", showarrow=False,
                                    font=dict(size=10, color="#FFFFFF" if v > 0.6 else INK))
        hfig.update_layout(
            **{**base_layout(340), "hovermode": "closest"},
            xaxis=dict(showgrid=False, tickangle=-35, ticks="", tickfont=dict(size=11)),
            yaxis=dict(showgrid=False, autorange="reversed", ticks=""),
        )
        st.plotly_chart(hfig, width="stretch", config={"displayModeBar": False})
    with c2:
        st.html('<div class="sec">How the weights drifted</div>')
        drift = weight_drift(sim)
        wfig = go.Figure()
        for i, f in enumerate(order):
            wfig.add_trace(go.Scatter(
                x=drift.index, y=drift[f], name=f, mode="lines", stackgroup="w",
                line=dict(width=0.5, color="#FAFAF9"), fillcolor=fund_colour(f, i),
                hovertemplate="%{y:.1f}%<extra>" + f + "</extra>"))
        wfig.update_layout(
            **{**base_layout(340), "legend": dict(orientation="h", x=0, y=-0.18, font=dict(size=11))},
            xaxis=dict(showgrid=False, showline=True, linecolor=LINE),
            yaxis=dict(gridcolor=LINE, ticksuffix="%", range=[0, 100], side="right"),
        )
        st.plotly_chart(wfig, width="stretch", config={"displayModeBar": False})

    if bench is None:
        st.html('<p class="note">Add an index-fund benchmark by running <code>python mf_data_ingestion.py</code> '
                "with network access; it writes <code>benchmark_nav_history.csv</code>, and the comparison "
                "rows above appear on the next load.</p>")

# =====================================================================
# Method
# =====================================================================
with tab_method:
    st.html(
        f"""
        <div class="sec first">Data</div>
        <p class="prose">{navs.shape[1]} direct-growth funds from AMFI NAVs, {len(navs)} trading days from
        {since:%d %b %Y} to {as_of:%d %b %Y}. Missing days are carried forward from the last published NAV.</p>
        <div class="sec">Simulation</div>
        <p class="prose">{inr(float(sip_per_fund))} is bought in every fund on the first trading day of each
        month at that day's NAV, fractional units allowed. No fees, taxes or exit loads are modelled.</p>
        <div class="sec">Definitions</div>
        <dl class="defs">
          <dt>XIRR</dt><dd>The yearly rate that sets the net present value of the dated deposits and the final
            value to zero, using a 365-day year as Excel does.</dd>
          <dt>Volatility, Sharpe, drawdown</dt><dd>Computed on time-weighted returns, with each day's deposit
            removed, so contributions are never counted as gains. Volatility uses 252 trading days.</dd>
          <dt>Share of risk</dt><dd>weight × (covariance with the portfolio) ÷ portfolio variance. The shares
            add to 100%; a hedge can be negative.</dd>
          <dt>Diversification ratio</dt><dd>Weighted average of the funds' own volatilities divided by the
            portfolio's volatility. Above 1 means the funds offset each other.</dd>
          <dt>XIRR ÷ drawdown</dt><dd>Return earned per point of worst fall. Higher is better.</dd>
          <dt>Sortino</dt><dd>Like Sharpe, but only returns below the risk-free rate count as risk.</dd>
        </dl>
        <div class="sec">Limits</div>
        <p class="prose">About {(as_of - since).days / 365:.1f} years of history is short and covers one market
        phase. Rankings can change. Gold carried much of the period's return, which is a fact about the period
        and not a forecast.</p>
        <div class="sec">Update data</div>
        """
    )
    if st.button("Refresh NAV data"):
        with st.spinner("Downloading the latest NAVs from AMFI"):
            try:
                import mf_data_ingestion as ingestion

                ingestion.build_nav_dataframe()
                try:
                    ingestion.build_nav_dataframe(ingestion.BENCHMARK_NAMES, ingestion.BENCHMARK_CSV_PATH)
                except Exception as exc:
                    st.warning(f"Benchmark update skipped: {exc}")
                st.cache_data.clear()
                st.rerun()
            except Exception as exc:
                st.error(f"Could not refresh: {exc}")
    st.html(f'<p class="note">Last NAV in the file: {as_of:%d %b %Y}. '
            'Or run <code>python mf_data_ingestion.py</code> and reload.</p>')
