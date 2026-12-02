import json
import os
import sys
import warnings
import time
import difflib
from datetime import datetime, timedelta
import pandas as pd
from mftool import Mftool

from portfolio import trailing_flat_start

warnings.filterwarnings("ignore", message=".*get_scheme_historical_nav_for_dates.*")  # mftool prefers history(), same data

FUND_NAMES = [
    "Axis Gold",
    "Axis Short Duration",
    "WhiteOak Capital Arbitrage",
    "Nippon India Large Cap",
    "Bandhan Small Cap",
]
# Other names AMFI may list a fund under. The column keeps the name used in FUND_NAMES.
# "Axis Short Duration" is listed as "Axis Short Term Fund" (SEBI category: Short Duration).
FUND_ALIASES = {"Axis Short Duration": ["Axis Short Term"]}
EXCLUDE_KEYWORDS = ["idcw", "dividend"]
REGULAR_PLAN_KEYWORDS = ["regular"]
_HERE = os.path.dirname(os.path.abspath(__file__))  # so it works from any working directory
CSV_PATH = os.path.join(_HERE, "mutual_fund_nav_history.csv")

# A broad index fund used only as a yardstick in the dashboard, never as a holding.
# Matched by name like the funds above, so check the printed match the first time you run it.
BENCHMARK_NAMES = ["UTI Nifty 50 Index Fund"]
BENCHMARK_CSV_PATH = os.path.join(_HERE, "benchmark_nav_history.csv")

def _normalize_search_results(raw) -> dict:
    if not raw: return {}
    if isinstance(raw, dict): return {str(k): str(v) for k, v in raw.items()}
    if isinstance(raw, list):
        return {str(i.get("schemeCode") or i.get("code")): str(i.get("schemeName") or i.get("name")) 
                for i in raw if isinstance(i, dict) and (i.get("schemeCode") or i.get("code"))}
    return {}

def _score_candidate(fund_name: str, candidate_name: str) -> float:
    lower_candidate = candidate_name.lower()
    if any(bad in lower_candidate for bad in EXCLUDE_KEYWORDS + REGULAR_PLAN_KEYWORDS): return -1.0
    if "growth" not in lower_candidate or "direct" not in lower_candidate: return -1.0
    return difflib.SequenceMatcher(None, fund_name.lower(), lower_candidate).ratio()

def _all_schemes(mf: Mftool) -> dict:
    """code -> name for every scheme AMFI lists. get_scheme_codes() is the stable part of mftool;
    its search helper has changed shape between versions, so matching is done here instead."""
    return _normalize_search_results(mf.get_scheme_codes())


def _full_name(mf: Mftool, code: str) -> str | None:
    """The scheme's full name (with plan and option) from the NAV service, or None."""
    try:
        details = mf.get_scheme_details(code)
        return str(details["scheme_name"]) if details else None
    except Exception:
        return None


def find_best_scheme_code(mf: Mftool, fund_name: str, schemes: dict | None = None):
    """Direct-plan, growth-option scheme whose name contains every word of `fund_name`.

    AMFI's list now repeats the bare fund name for every plan variant ("Axis Gold Fund" x4), so
    when the list itself does not say Direct/Growth, each candidate's full name is looked up.
    """
    schemes = schemes if schemes is not None else _all_schemes(mf)
    words = fund_name.lower().split()
    candidates = {c: n for c, n in schemes.items() if all(w in n.lower() for w in words)}

    scored = [(code, name, _score_candidate(fund_name, name)) for code, name in candidates.items()]
    scored = [c for c in scored if c[2] > 0]

    if not scored and candidates:
        for code in list(candidates)[:40]:  # a handful of variants per fund; cap to stay polite
            full = _full_name(mf, code)
            if full:
                score = _score_candidate(fund_name, full)
                if score > 0:
                    scored.append((code, full, score))

    if not scored:
        return None
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[0][0], scored[0][1]


def _explain_miss(fund_name: str, schemes: dict) -> None:
    """Show what the list holds for this name, so a mismatch is easy to diagnose."""
    first = fund_name.lower().split()[0]
    words = fund_name.lower().split()
    n_match = sum(all(w in n.lower() for w in words) for n in schemes.values())
    print(f"  {n_match} scheme(s) contain every word of '{fund_name}', but none resolved to a direct-growth plan.", file=sys.stderr)
    near = [n for n in schemes.values() if first in n.lower()]
    close = difflib.get_close_matches(fund_name, near or list(schemes.values()), n=5, cutoff=0.3)
    print(f"  Closest names in the AMFI list for '{fund_name}':", file=sys.stderr)
    for name in close:
        print(f"    {name}", file=sys.stderr)


SCHEME_CACHE_PATH = os.path.join(_HERE, "scheme_codes.json")


def _load_scheme_cache() -> dict:
    try:
        with open(SCHEME_CACHE_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def _save_scheme_cache(cache: dict) -> None:
    try:
        with open(SCHEME_CACHE_PATH, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, indent=2)
    except OSError as exc:
        print(f"Could not save {SCHEME_CACHE_PATH}: {exc}", file=sys.stderr)


def setup_scheme_codes(mf: Mftool, fund_names: list[str]) -> dict:
    """Match each fund name to an AMFI scheme, falling back to the last match that worked."""
    try:
        schemes = _all_schemes(mf)
        total = len(schemes)
    except Exception as exc:
        schemes, total = {}, 0
        print(f"ERROR: could not download the AMFI scheme list ({exc}).", file=sys.stderr)
    if total == 0:
        print("The AMFI scheme list is empty. Check your internet connection, VPN, proxy or firewall "
              "(https://www.amfiindia.com must be reachable), then run this again.", file=sys.stderr)
    else:
        print(f"AMFI scheme list loaded: {total} schemes.")

    cache = _load_scheme_cache()
    resolved = {}
    for fund_name in fund_names:
        result = find_best_scheme_code(mf, fund_name, schemes) if total else None
        for alias in FUND_ALIASES.get(fund_name, []):
            if result or not total:
                break
            result = find_best_scheme_code(mf, alias, schemes)
            if result:
                print(f"  ('{fund_name}' is listed by AMFI as '{alias}')")
        if result:
            resolved[fund_name] = {"code": result[0], "matched_name": result[1]}
            cache[fund_name] = resolved[fund_name]
            print(f"  {fund_name} -> {result[1]} ({result[0]})")
        elif fund_name in cache:
            resolved[fund_name] = cache[fund_name]
            print(f"  {fund_name} -> using saved match {cache[fund_name]['matched_name']}")
        else:
            print(f"WARNING: no direct-growth scheme found for '{fund_name}'; it will be missing from the CSV.", file=sys.stderr)
            if total:
                _explain_miss(fund_name, schemes)
    _save_scheme_cache(cache)
    return resolved

def fetch_historical_nav(mf: Mftool, scheme_code: str, start_date: datetime, end_date: datetime) -> pd.Series:
    start_str = start_date.strftime("%d-%m-%Y")
    end_str = end_date.strftime("%d-%m-%Y")
    raw_data = None
    for attempt in range(3):  # the AMFI endpoint drops requests now and then
        try:
            raw_data = mf.get_scheme_historical_nav_for_dates(scheme_code, start_str, end_str)
            break
        except Exception as exc:
            print(f"    -> attempt {attempt + 1} failed: {exc}", file=sys.stderr)
            time.sleep(2 * (attempt + 1))
    
    # 1. Safely handle whatever unpredictable format the API returns
    if isinstance(raw_data, dict): 
        df = pd.DataFrame(raw_data.get("data", []))
    elif isinstance(raw_data, list):
        df = pd.DataFrame(raw_data)
    else:
        df = pd.DataFrame()

    if df.empty: 
        return pd.Series(dtype=float)

    # 2. FIXED: Force all column names to be strings before applying .lower()
    df.columns = [str(c).lower() for c in df.columns]

    # 3. FIXED: If the API returned a text error instead of a table, it won't have a 'date' column
    if "date" not in df.columns or "nav" not in df.columns:
        print(f"    -> No NAV published yet for {start_str}")
        return pd.Series(dtype=float)

    # Clean and format the valid data
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    
    return df.dropna(subset=["date", "nav"]).sort_values("date").set_index("date")["nav"]

def nav_matches(cached: float, fetched: float, tolerance: float = 0.002) -> bool:
    """Two NAVs for the same date agree to within 0.2% (published NAVs are rounded to 4 places)."""
    return cached > 0 and abs(fetched / cached - 1) <= tolerance


def find_lagging_funds(merged: pd.DataFrame, tolerance_days: int = 7) -> dict:
    """Funds whose latest real NAV is well behind the newest date in the file."""
    newest = merged.index.max()
    last_valid = merged.apply(pd.Series.last_valid_index)
    return {c: d for c, d in last_valid.items() if d is not None and (newest - d).days > tolerance_days}


def check_continuity(mf: Mftool, fund_name: str, code: str, existing_df: pd.DataFrame, until=None) -> None:
    """Confirm the matched scheme reproduces the NAV already saved on a real (not carried-forward) date."""
    if existing_df.empty or fund_name not in existing_df.columns:
        return
    cached = existing_df[fund_name].dropna()
    if until is not None:
        cached = cached.loc[:until]
    if cached.empty:
        return
    # Compare at the last real data point: a forward-filled tail would only echo itself.
    anchor = trailing_flat_start(cached) or cached.index.max()
    fetched = fetch_historical_nav(mf, code, anchor - timedelta(days=5), anchor + timedelta(days=1))
    common = fetched.index.intersection(cached.index)
    if len(common) == 0:
        print(f"  Could not verify '{fund_name}' against saved history (no overlapping date).")
        return
    d = anchor if anchor in common else common.max()
    if nav_matches(float(cached.loc[d]), float(fetched.loc[d])):
        print(f"  Verified: '{fund_name}' matches the saved NAV on {d.date()} ({fetched.loc[d]:.4f}).")
    else:
        print(f"WARNING: '{fund_name}' NAV on {d.date()} is {fetched.loc[d]:.4f}, but the saved history has "
              f"{cached.loc[d]:.4f}. The matched scheme may be a different fund.", file=sys.stderr)


def merge_nav(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """New values win cell by cell; saved values fill the rest. Column order is kept."""
    if existing.empty:
        return new
    merged = new.combine_first(existing)
    cols = list(existing.columns) + [c for c in new.columns if c not in existing.columns]
    return merged[cols].sort_index()


def build_nav_dataframe(fund_names=FUND_NAMES, csv_path=CSV_PATH):
    mf = Mftool()
    resolved = setup_scheme_codes(mf, fund_names)

    end_date = datetime.today()
    existing_df = pd.DataFrame()
    start_date = end_date - timedelta(days=365 * 3)

    if os.path.exists(csv_path):
        existing_df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
        if not existing_df.empty:
            start_date = existing_df.index.max() + timedelta(days=1)
            print(f"Found cached data up to {existing_df.index.max().date()}. Fetching delta...")

    # A fund whose saved NAV has not moved for ~2 weeks was carried forward over missing data
    # (for example after a failed match). Re-download from the day it stopped moving.
    repairs = {}
    if not existing_df.empty:
        for fund_name in resolved:
            if fund_name in existing_df.columns:
                flat = trailing_flat_start(existing_df[fund_name])
                if flat is not None:
                    repairs[fund_name] = flat
                    print(f"  '{fund_name}' shows the same NAV since {flat.date()}; re-downloading from then.")

    if start_date > end_date and not repairs:
        print("Data is already up to date for today. Skipping fetch.")
        return existing_df

    series_by_fund = {}
    for fund_name, info in resolved.items():
        check_continuity(mf, fund_name, info["code"], existing_df, until=repairs.get(fund_name))
        print(f"Fetching delta for '{fund_name}'...")
        fund_start = min(start_date, repairs[fund_name]) if fund_name in repairs else start_date
        series_by_fund[fund_name] = fetch_historical_nav(mf, info["code"], fund_start, end_date)
        time.sleep(0.5)

    new_data = pd.DataFrame(series_by_fund).dropna(axis=1, how="all")

    if not new_data.empty:
        merged = merge_nav(existing_df, new_data)
    else:
        merged = existing_df
        print("No new NAV data available yet. Keeping existing history.")

    if not merged.empty:
        merged.index.name = "date"
        merged = merged.sort_index()
        for fund, last in find_lagging_funds(merged).items():
            print(f"WARNING: '{fund}' has no NAV after {last.date()}; its value is carried forward and will "
                  "look flat. Fix the match above and run this again.", file=sys.stderr)
        merged = merged.ffill().dropna(how="all")
        merged.to_csv(csv_path, index_label="date")
        print(f"Saved NAV history to {csv_path}")

    return merged


if __name__ == "__main__":
    build_nav_dataframe()
    try:
        build_nav_dataframe(BENCHMARK_NAMES, BENCHMARK_CSV_PATH)
    except Exception as exc:  # the benchmark is optional; never fail the main update
        print(f"Benchmark update skipped: {exc}", file=sys.stderr)