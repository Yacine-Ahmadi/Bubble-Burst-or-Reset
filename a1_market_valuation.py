"""
a1_market_valuation.py  -  Module A1: market-level valuation (CAPE and Excess CAPE Yield)

What it does
------------
1. Reads Robert Shiller's monthly dataset (ie_data.xls) from data/raw/.
2. Rebuilds real prices, real earnings and CAPE yourself from the raw columns
   (nominal price P, nominal earnings E, CPI, 10-year Treasury yield GS10).
3. Builds the 10-year real interest rate the way Shiller does
   (GS10 minus annualized CPI inflation over the previous 10 years) and the
   Excess CAPE Yield:  ECY = 1/CAPE - real rate.
4. Checks your CAPE against the CAPE column in Shiller's own file.
5. Prints a peak-vs-peak comparison table (Dec 1999, Mar 2000, Oct 2026, latest)
   and saves a clean CSV and three charts.

How to run
----------
    pip install pandas numpy matplotlib xlrd openpyxl
    python a1_market_valuation.py                       # uses data/raw/ie_data.xls
    python a1_market_valuation.py --file data/raw/ie_data.xls --fill-earnings

--fill-earnings carries the last reported earnings forward for the most recent
months (Shiller's E column lags the price by a few months). Results for those
months are flagged as estimates in the CSV.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "figures"

# Dates you will compare. Change them here, nowhere else.
KEY_DATES = {
    "Dec 1999 (CAPE record)": "1999-12",
    "Mar 2000 (Nasdaq peak)": "2000-03",
    "Oct 2007 (pre-GFC peak)": "2007-10",
    "Oct 2026 (AI peak)": "2026-10",
}


# ---------------------------------------------------------------------------
# Step 1: load Shiller's file
# ---------------------------------------------------------------------------
def shiller_date(x) -> pd.Timestamp | None:
    """Shiller writes dates as YYYY.MM floats, so October appears as 1871.1, not 1871.10."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v) or not 1800 <= v < 2200:
        return None
    s = f"{v:.2f}"
    year, month = int(s[:4]), int(s[5:7])
    if not 1 <= month <= 12:
        return None
    return pd.Timestamp(year=year, month=month, day=1)


def load_shiller(path: Path) -> pd.DataFrame:
    """Return monthly P, D, E, CPI, GS10 (+ Shiller's own CAPE/ECY if found)."""
    if path.suffix.lower() == ".csv":
        raw = pd.read_csv(path, header=None)
    else:
        raw = pd.read_excel(path, sheet_name="Data", header=None)

    # The data block starts at the first row whose column A looks like 1871.01
    first = next(i for i, v in raw.iloc[:, 0].items() if shiller_date(v) is not None)
    header_text = raw.iloc[:first].apply(
        lambda col: " ".join(str(v) for v in col if pd.notna(v)).strip())

    def find_col(*words, exclude=()):
        """First column whose header contains all `words` and none of `exclude` (whole words)."""
        for j, h in header_text.items():
            tokens = set(h.lower().replace("/", " ").split())
            if all(w in tokens for w in words) and not tokens & set(exclude):
                return j
        return None

    data = raw.iloc[first:].copy()
    data["date"] = data.iloc[:, 0].map(shiller_date)
    data = data.dropna(subset=["date"]).set_index("date")

    # Columns A-G are stable across file versions: Date, P, D, E, CPI, Date Fraction, GS10
    df = pd.DataFrame({
        "P": data.iloc[:, 1], "D": data.iloc[:, 2], "E": data.iloc[:, 3],
        "CPI": data.iloc[:, 4], "GS10": data.iloc[:, 6],
    }).apply(pd.to_numeric, errors="coerce")

    cape_col = find_col("cape", exclude=("tr", "excess", "yield"))
    ecy_col = find_col("excess", "cape")
    if cape_col is not None:
        df["CAPE_shiller"] = pd.to_numeric(data.iloc[:, cape_col], errors="coerce")
    if ecy_col is not None:
        df["ECY_shiller"] = pd.to_numeric(data.iloc[:, ecy_col], errors="coerce")
    return df[~df.index.duplicated()].sort_index()


# ---------------------------------------------------------------------------
# Step 2: rebuild CAPE and ECY
# ---------------------------------------------------------------------------
def build_cape_ecy(df: pd.DataFrame, fill_earnings: bool = False) -> pd.DataFrame:
    out = df.copy()
    out = out[out["P"].notna() & out["CPI"].notna()]

    out["E_is_estimate"] = False
    if fill_earnings:
        last_e = out["E"].last_valid_index()
        out.loc[out.index > last_e, "E_is_estimate"] = True
        out["E"] = out["E"].ffill()

    cpi_now = out["CPI"].iloc[-1]
    out["real_price"] = out["P"] * cpi_now / out["CPI"]
    out["real_earnings"] = out["E"] * cpi_now / out["CPI"]

    # CAPE = real price / average real earnings over the previous 120 months
    avg10 = out["real_earnings"].rolling(120, min_periods=120).mean()
    out["CAPE"] = out["real_price"] / avg10
    out["cape_yield"] = 1 / out["CAPE"]

    # Shiller-style 10-year real rate: GS10 minus annualized inflation over the prior 10 years
    infl_10y = (out["CPI"] / out["CPI"].shift(120)) ** (1 / 10) - 1
    out["real_rate_10y"] = out["GS10"] / 100 - infl_10y
    out["ECY"] = out["cape_yield"] - out["real_rate_10y"]

    # Where CAPE sits in its own history up to that month (no look-ahead)
    out["CAPE_pctile_to_date"] = out["CAPE"].expanding(min_periods=120).rank(pct=True)
    return out


# ---------------------------------------------------------------------------
# Step 3: checks and summary
# ---------------------------------------------------------------------------
def validate(out: pd.DataFrame) -> None:
    if "CAPE_shiller" not in out:
        print("Shiller's CAPE column not found; skipping the check.")
        return
    both = out[["CAPE", "CAPE_shiller"]].dropna()
    gap = (both["CAPE"] - both["CAPE_shiller"]).abs()
    print(f"CAPE check vs Shiller's column: {len(both)} months, "
          f"median abs gap {gap.median():.3f}, max gap {gap.max():.3f} "
          f"(on {gap.idxmax():%Y-%m})")
    if gap.median() > 0.25:
        print("  -> Large gap: check the column mapping and the date parsing first.")


def summary_table(out: pd.DataFrame) -> pd.DataFrame:
    dates = dict(KEY_DATES)
    dates["Latest month"] = out["CAPE"].last_valid_index().strftime("%Y-%m")
    rows = []
    for label, ym in dates.items():
        ts = pd.Timestamp(ym + "-01")
        if ts not in out.index or pd.isna(out.at[ts, "CAPE"]):
            rows.append({"point": label, "month": ym, "note": "not in file yet"})
            continue
        r = out.loc[ts]
        rows.append({
            "point": label, "month": ym,
            "CAPE": round(r["CAPE"], 1),
            "CAPE yield %": round(100 * r["cape_yield"], 2),
            "10y real rate %": round(100 * r["real_rate_10y"], 2),
            "ECY %": round(100 * r["ECY"], 2),
            "CAPE percentile (history to date)": round(100 * r["CAPE_pctile_to_date"], 1),
            "earnings estimated": bool(r["E_is_estimate"]),
        })
    return pd.DataFrame(rows).set_index("point")


# ---------------------------------------------------------------------------
# Step 4: charts
# ---------------------------------------------------------------------------
def make_charts(out: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    marks = {"Mar 2000": "2000-03-01", "Oct 2026": "2026-10-01"}
    median = out["CAPE"].median()

    def mark(ax, series):
        for label, d in marks.items():
            ts = pd.Timestamp(d)
            if ts in series.index and pd.notna(series.get(ts)):
                ax.axvline(ts, color="0.6", lw=0.8, ls="--")
                ax.annotate(f"{label}: {series[ts]:.1f}" if series.name == "CAPE"
                            else f"{label}: {100*series[ts]:.1f}%",
                            (ts, series[ts]), xytext=(6, 6), textcoords="offset points",
                            fontsize=9)

    # Chart 1: CAPE since 1990, both peaks marked
    s = out.loc["1990":, "CAPE"].rename("CAPE")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(s.index, s, color="#1f4e9c", lw=1.6)
    ax.axhline(median, color="0.5", lw=0.8)
    ax.text(s.index[0], median + 0.6, f"Median since 1881: {median:.1f}", fontsize=8, color="0.4")
    mark(ax, s)
    latest = s.last_valid_index()
    ax.set_title(f"S&P 500 CAPE: {s[latest]:.1f} in {latest:%b %Y} vs {out['CAPE'].max():.1f} record",
                 loc="left")
    ax.set_ylabel("CAPE (x)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "Source: Robert Shiller data (ie_data.xls); own calculation", fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "A1_cape_1990_today.png", dpi=200)

    # Chart 2: ECY since 1990
    e = out.loc["1990":, "ECY"].rename("ECY")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(e.index, 100 * e, color="#1f4e9c", lw=1.6)
    ax.axhline(0, color="0.3", lw=0.8)
    for label, d in marks.items():
        ts = pd.Timestamp(d)
        if ts in e.index and pd.notna(e.get(ts)):
            ax.axvline(ts, color="0.6", lw=0.8, ls="--")
            ax.annotate(f"{label}: {100*e[ts]:.1f}%", (ts, 100 * e[ts]),
                        xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_title("Excess CAPE Yield: how much stocks offer over real 10-year bonds", loc="left")
    ax.set_ylabel("ECY (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "ECY = 1/CAPE - (10y Treasury - trailing 10y CPI inflation). Source: Shiller data",
             fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "A1_ecy_1990_today.png", dpi=200)

    # Chart 3: full history with percentile bands
    full = out["CAPE"].dropna()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(full.index, full, color="#1f4e9c", lw=1.1)
    for q, ls in [(0.5, "-"), (0.9, "--"), (0.99, ":")]:
        v = full.quantile(q)
        ax.axhline(v, color="0.5", lw=0.8, ls=ls)
        ax.text(full.index[0], v + 0.6, f"{int(q*100)}th pct: {v:.1f}", fontsize=8, color="0.4")
    last = full.index[-1]
    pct = (full < full.iloc[-1]).mean() * 100
    ax.set_title(f"CAPE since 1881: {full.iloc[-1]:.1f} in {last:%b %Y} is above "
                 f"{pct:.0f}% of all months on record", loc="left")
    ax.set_ylabel("CAPE (x)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "Source: Robert Shiller data (ie_data.xls); own calculation",
             fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "A1_cape_full_history.png", dpi=200)
    plt.close("all")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=str(RAW / "ie_data.xls"))
    ap.add_argument("--fill-earnings", action="store_true",
                    help="carry the last reported E forward for the newest months (flagged)")
    args = ap.parse_args()

    df = load_shiller(Path(args.file))
    print(f"Loaded {len(df)} months: {df.index.min():%Y-%m} to {df.index.max():%Y-%m}; "
          f"last month with earnings: {df['E'].last_valid_index():%Y-%m}")

    out = build_cape_ecy(df, fill_earnings=args.fill_earnings)
    validate(out)

    table = summary_table(out)
    pd.set_option("display.width", 160)
    print("\nPeak-vs-peak comparison\n", table.to_string())

    CLEAN.mkdir(parents=True, exist_ok=True)
    cols = ["P", "E", "CPI", "GS10", "real_price", "real_earnings", "CAPE", "cape_yield",
            "real_rate_10y", "ECY", "CAPE_pctile_to_date", "E_is_estimate"]
    cols += [c for c in ("CAPE_shiller", "ECY_shiller") if c in out]
    out[cols].to_csv(CLEAN / "a1_cape_ecy.csv", index_label="date")
    table.to_csv(CLEAN / "a1_summary_table.csv")
    make_charts(out)
    print(f"\nSaved data/clean/a1_cape_ecy.csv, data/clean/a1_summary_table.csv and 3 charts in figures/")


if __name__ == "__main__":
    main()
