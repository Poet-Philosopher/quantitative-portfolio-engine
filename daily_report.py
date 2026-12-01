"""Daily email briefing: momentum signals per fund plus headlines for the large-cap heavyweights.

Credentials come from the environment (or a local .env file), never from this file:
    SMTP_USER, SMTP_PASSWORD (a Google App Password), REPORT_TO (defaults to SMTP_USER)

    python daily_report.py             # refresh data, send the email
    python daily_report.py --preview   # refresh data, write report_preview.html, send nothing
"""
from __future__ import annotations

import argparse
import os
import smtplib
import sys
from dataclasses import dataclass
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from html import escape
from pathlib import Path

import pandas as pd

CSV_PATH = Path(__file__).with_name("mutual_fund_nav_history.csv")
PREVIEW_PATH = Path(__file__).with_name("report_preview.html")

# Large-cap names behind the Nippon India Large Cap holding
HEAVYWEIGHTS = {"Reliance": "RELIANCE.NS", "HDFC Bank": "HDFCBANK.NS", "ICICI Bank": "ICICIBANK.NS"}


def load_env_file(path: Path = Path(__file__).with_name(".env")) -> None:
    """Minimal .env reader so the script runs under cron without extra dependencies."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


@dataclass(frozen=True)
class Signal:
    fund: str
    price: float
    above_sma50: bool | None  # None when there is not enough history yet
    golden_cross: bool
    drawdown_pct: float


def calculate_signals(df: pd.DataFrame) -> list[Signal]:
    signals = []
    for fund in df.columns:
        series = df[fund].dropna()
        sma_50 = series.rolling(50).mean().iloc[-1]
        sma_200 = series.rolling(200).mean().iloc[-1]
        drawdown = (series.iloc[-1] / series.cummax().iloc[-1] - 1) * 100
        signals.append(
            Signal(
                fund=fund,
                price=float(series.iloc[-1]),
                above_sma50=None if pd.isna(sma_50) else bool(series.iloc[-1] > sma_50),
                golden_cross=bool(pd.notna(sma_50) and pd.notna(sma_200) and sma_50 > sma_200),
                drawdown_pct=float(drawdown),
            )
        )
    return signals


def fetch_headlines(limit: int = 2) -> dict[str, list[tuple[str, str]]]:
    """Top headlines per heavyweight. Handles both the old and the new yfinance news layout."""
    try:
        import yfinance as yf
    except ImportError:
        return {}
    out: dict[str, list[tuple[str, str]]] = {}
    for name, ticker in HEAVYWEIGHTS.items():
        try:
            items = yf.Ticker(ticker).news[:limit]
        except Exception:
            out[name] = []
            continue
        rows = []
        for item in items:
            content = item.get("content", item)
            title = content.get("title") or "Untitled"
            url = (
                (content.get("canonicalUrl") or {}).get("url")
                or content.get("link")
                or content.get("url")
                or ""
            )
            rows.append((title, url))
        out[name] = rows
    return out


# ---------- rendering ----------
INK, MUTED, LINE, ACCENT, NEG = "#18181B", "#71717A", "#E7E7E4", "#0F6B5A", "#A4372E"


def render_html(signals: list[Signal], news: dict[str, list[tuple[str, str]]], as_of: str) -> str:
    rows = []
    for s in signals:
        if s.above_sma50 is None:
            trend, colour = "Not enough history", MUTED
        elif s.above_sma50:
            trend, colour = "Above 50-day average", ACCENT
        else:
            trend, colour = "Below 50-day average", NEG
        cross = " · 50-day above 200-day" if s.golden_cross else ""
        rows.append(
            f'<tr><td style="padding:12px 0;border-bottom:1px solid {LINE};">'
            f'<div style="font-weight:500;">{escape(s.fund)}</div>'
            f'<div style="font-size:13px;color:{MUTED};margin-top:2px;">'
            f'<span style="color:{colour};">{trend}</span>{cross}</div></td>'
            f'<td align="right" style="padding:12px 0;border-bottom:1px solid {LINE};'
            f'font-size:13px;color:{MUTED};white-space:nowrap;">{s.drawdown_pct:.1f}% from peak</td></tr>'
        )

    news_blocks = []
    for name, items in news.items():
        links = "".join(
            f'<li style="margin:6px 0;">'
            + (f'<a href="{escape(url, quote=True)}" style="color:{INK};">{escape(title)}</a>' if url.startswith("http") else escape(title))
            + "</li>"
            for title, url in items
        ) or f'<li style="color:{MUTED};">No headlines available</li>'
        news_blocks.append(
            f'<div style="font-weight:500;margin-top:16px;">{escape(name)}</div>'
            f'<ul style="margin:4px 0 0;padding-left:18px;font-size:14px;line-height:20px;">{links}</ul>'
        )

    return f"""<!doctype html><html lang="en"><body style="margin:0;background:#FAFAF9;">
<div style="max-width:560px;margin:0 auto;padding:32px 20px;font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;color:{INK};line-height:1.5;">
  <div style="font-size:13px;color:{MUTED};">Data as of {escape(as_of)}</div>
  <h1 style="font-size:22px;font-weight:500;margin:4px 0 24px;letter-spacing:-0.01em;">Daily portfolio briefing</h1>
  <div style="font-size:15px;font-weight:500;margin-bottom:4px;">Momentum</div>
  <table width="100%" cellspacing="0" cellpadding="0" style="font-size:14px;">{''.join(rows)}</table>
  <div style="font-size:15px;font-weight:500;margin-top:32px;">Large-cap headlines</div>
  {''.join(news_blocks) or f'<p style="color:{MUTED};font-size:14px;">News is unavailable right now.</p>'}
  <p style="font-size:12px;color:{MUTED};margin-top:32px;">Signals describe past prices and are not advice.</p>
</div></body></html>"""


def render_text(signals: list[Signal], as_of: str) -> str:
    lines = [f"Daily portfolio briefing, data as of {as_of}", ""]
    for s in signals:
        trend = {None: "not enough history", True: "above 50-day average", False: "below 50-day average"}[s.above_sma50]
        lines.append(f"{s.fund}: {trend}, {s.drawdown_pct:.1f}% from peak")
    return "\n".join(lines)


def send_email(html: str, text: str, subject: str) -> None:
    user = os.environ.get("SMTP_USER")
    password = os.environ.get("SMTP_PASSWORD")
    if not user or not password:
        raise SystemExit("Set SMTP_USER and SMTP_PASSWORD (see .env.example), or use --preview.")
    receiver = os.environ.get("REPORT_TO", user)

    msg = MIMEMultipart("alternative")
    msg["Subject"], msg["From"], msg["To"] = subject, user, receiver
    msg.attach(MIMEText(text, "plain"))
    msg.attach(MIMEText(html, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
        server.login(user, password)
        server.send_message(msg)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--preview", action="store_true", help="write report_preview.html instead of sending")
    parser.add_argument("--no-refresh", action="store_true", help="skip the NAV download")
    args = parser.parse_args()

    load_env_file()
    if not args.no_refresh:
        import mf_data_ingestion

        mf_data_ingestion.build_nav_dataframe()

    df = pd.read_csv(CSV_PATH, parse_dates=["date"], index_col="date").sort_index()
    as_of = f"{df.index.max():%d %b %Y}"
    signals = calculate_signals(df)
    html = render_html(signals, fetch_headlines(), as_of)
    text = render_text(signals, as_of)

    if args.preview:
        PREVIEW_PATH.write_text(html, encoding="utf-8")
        print(f"Wrote {PREVIEW_PATH.name}")
        return 0
    try:
        send_email(html, text, f"Portfolio briefing, {as_of}")
    except (smtplib.SMTPException, OSError) as exc:
        print(f"Failed to send email: {exc}", file=sys.stderr)
        return 1  # non-zero so cron / CI notices
    print("Briefing sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
