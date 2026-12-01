from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio import holdings_table, risk_metrics, simulate_sip

HERE = Path(__file__).parent
CSV_PATH = HERE / "mutual_fund_nav_history.csv"

INK, INK_3, LINE, ACCENT = "#18181B", "#71717A", "rgba(24,24,27,0.09)", "#0F6B5A"

st.set_page_config(page_title="Portfolio", page_icon=None, layout="wide")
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


# ---------- data ----------
@st.cache_data
def load_navs(path: str, mtime: float) -> pd.DataFrame:
    """`mtime` is part of the cache key, so a refreshed CSV is picked up without a restart."""
    df = pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index()
    return df.dropna(how="all").ffill().dropna()


if not CSV_PATH.exists():
    st.error(
        f"`{CSV_PATH.name}` was not found next to app.py. "
        "Run `python mf_data_ingestion.py` to download it."
    )
    st.stop()

navs = load_navs(str(CSV_PATH), CSV_PATH.stat().st_mtime)

# ---------- header + assumptions ----------
head_l, head_r = st.columns([5, 1], vertical_alignment="center")
with head_r:
    with st.popover("Assumptions", width="stretch"):
        sip_per_fund = st.number_input("Monthly SIP per fund (₹)", 10, 100_000, 100, step=50)
        rf_pct = st.number_input("Risk-free rate (% a year)", 0.0, 15.0, 7.0, step=0.25)

sim = simulate_sip(navs, float(sip_per_fund))
risk = risk_metrics(sim, rf_pct / 100)
holdings = holdings_table(sim)

value = float(sim.value["Total"].iloc[-1])
invested = float(sim.invested["Total"].iloc[-1])
gain = value - invested
gain_pct = gain / invested * 100
as_of = navs.index[-1]
since = navs.index[0]

with head_l:
    st.html(
        f'<div class="top"><h1>SIP portfolio</h1>'
        f'<span class="asof">NAV as of {as_of:%d %b %Y}</span></div>'
    )

# ---------- headline ----------
st.html(
    f"""
    <section class="hero">
      <div class="label">Current value</div>
      <div class="figure">{inr(value)}</div>
      <div class="sub"><span class="{tone(gain)}">{inr(gain, 0) if gain < 0 else '+' + inr(gain)}
        ({pct(gain_pct, True)})</span> on {inr(invested)} invested since {since:%b %Y}</div>
    </section>
    """
)

# ---------- main chart ----------
frame = pd.DataFrame({"value": sim.value["Total"], "invested": sim.invested["Total"]})
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=frame.index, y=frame["invested"], name="Invested", mode="lines", line_shape="hv",
        line=dict(color="#A1A1AA", width=1.5),
        hovertemplate="₹%{y:,.0f}<extra>Invested</extra>",
    )
)
fig.add_trace(
    go.Scatter(
        x=frame.index, y=frame["value"], name="Value", mode="lines",
        line=dict(color=ACCENT, width=2.25),
        fill="tonexty", fillcolor="rgba(15,107,90,0.08)",
        hovertemplate="₹%{y:,.0f}<extra>Value</extra>",
    )
)
fig.update_layout(
    height=360, margin=dict(l=0, r=0, t=8, b=0),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Mono, ui-monospace, monospace", size=12, color=INK_3),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(color=INK, size=12)),
    legend=dict(orientation="h", x=0, y=1.12, xanchor="left", font=dict(size=12)),
    xaxis=dict(
        showgrid=False, showline=True, linecolor=LINE, ticks="outside", tickcolor=LINE,
        rangeselector=dict(
            buttons=[
                dict(count=3, label="3M", step="month", stepmode="backward"),
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
            x=1, xanchor="right", y=1.12, bgcolor="rgba(0,0,0,0)", activecolor="#E4E4E7",
            font=dict(size=12, color=INK),
        ),
    ),
    yaxis=dict(gridcolor=LINE, zeroline=False, tickprefix="₹", tickformat="~s", side="right"),
)
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---------- stats ----------
dd_date = risk.drawdown.idxmin()
xirr_txt = pct(risk.xirr * 100) if risk.xirr is not None else "n/a"
st.html(
    f"""
    <div class="stats">
      <div class="stat"><div class="k">Invested</div><div class="v">{inr(invested)}</div>
        <div class="n">{len(sim.sip_dates)} monthly instalments</div></div>
      <div class="stat"><div class="k">XIRR</div><div class="v">{xirr_txt}</div>
        <div class="n">annualised, dated cash flows</div></div>
      <div class="stat"><div class="k">Volatility</div><div class="v">{pct(risk.volatility * 100)}</div>
        <div class="n">annualised, time-weighted</div></div>
      <div class="stat"><div class="k">Max drawdown</div><div class="v neg">{pct(risk.max_drawdown * 100)}</div>
        <div class="n">trough {dd_date:%b %Y}</div></div>
      <div class="stat"><div class="k">Sharpe ratio</div><div class="v">{risk.sharpe:.2f}</div>
        <div class="n">vs {rf_pct:.2f}% risk-free</div></div>
    </div>
    """
)

# ---------- holdings ----------
max_weight = float(holdings["weight"].max())
rows = "".join(
    f"""
    <tr>
      <td class="name">{escape(str(fund))}</td>
      <td class="mono hide-sm">{inr(r.invested)}</td>
      <td class="mono">{inr(r.value)}</td>
      <td class="mono {tone(r.gain_pct)}">{pct(r.gain_pct, True)}</td>
      <td><div class="bar"><i><b style="width:{r.weight / max_weight * 100:.1f}%"></b></i><span>{r.weight:.1f}%</span></div></td>
    </tr>
    """
    for fund, r in holdings.iterrows()
)
st.html(
    f"""
    <div class="sec">Holdings</div>
    <table class="hold">
      <thead><tr><th>Fund</th><th class="mono hide-sm">Invested</th><th class="mono">Value</th>
        <th class="mono">Return</th><th class="mono">Weight</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    <p class="note">Simulated: {inr(float(sip_per_fund))} bought in each fund on the first trading
    day of every month, at that day's NAV. Risk figures strip deposits out, so contributions are
    never counted as gains. Past performance does not predict future returns.</p>
    """
)
