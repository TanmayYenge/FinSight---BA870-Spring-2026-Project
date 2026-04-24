"""
scripts/build_benchmarks.py
============================
OFFLINE SCRIPT — Run this ONCE on your WRDS/Compustat data.

OUTPUT:
    assets/industry_benchmarks.csv

HOW TO RUN:
    python scripts/build_benchmarks.py --input data/compustat_annual.csv

WHAT IT COMPUTES:
    For each industry group (and "All Companies" as a catchall),
    this script computes P25 / median / P75 for every ratio that
    health_scorer.py uses.  The app reads these percentiles at runtime
    to replace hard-coded textbook thresholds with data-driven ones.

ALIGNMENT WITH TRAINING SCRIPT:
    Uses the same debt definition (dltt + dlc) and equity definition
    (ceq preferred, seq as fallback) as train_distress_model.py so
    leverage benchmarks and the ML model speak the same language.

INDUSTRY CLASSIFICATION (SIC codes):
    Technology     7370-7379
    Healthcare     8000-8099
    Finance        6000-6999
    Manufacturing  2000-3999
    Retail         5200-5999
    Energy         1300-1499
    Utilities      4900-4999
    Other          everything else
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

ASSETS_DIR  = Path(__file__).parent.parent / "assets"
OUTPUT_PATH = ASSETS_DIR / "industry_benchmarks.csv"

# Full ratio set — must match health_scorer.py RATIO_CATEGORIES
FEATURES = [
    "current_ratio",
    "quick_ratio",
    "cash_ratio",
    "gross_margin",
    "net_margin",
    "roa",
    "roe",
    "debt_to_equity",
    "debt_to_assets",
    "asset_turnover",
    "receivables_days",
    "interest_coverage",
]

SIC_MAP = {
    "Technology":    (7370, 7379),
    "Healthcare":    (8000, 8099),
    "Finance":       (6000, 6999),
    "Manufacturing": (2000, 3999),
    "Retail":        (5200, 5999),
    "Energy":        (1300, 1499),
    "Utilities":     (4900, 4999),
}


def _assign_industry(sic) -> str:
    try:
        sic = int(sic)
    except Exception:
        return "Other"
    for name, (lo, hi) in SIC_MAP.items():
        if lo <= sic <= hi:
            return name
    return "Other"


def _col(df: pd.DataFrame, *names) -> pd.Series:
    for n in names:
        if n in df.columns:
            return df[n].astype(float)
    return pd.Series(np.nan, index=df.index)


def build_benchmarks(input_path: str) -> pd.DataFrame:
    print("=" * 60)
    print("  FinSight — Building Industry Benchmarks from WRDS")
    print("=" * 60)

    df = pd.read_csv(input_path, low_memory=False)
    print(f"Loaded {len(df):,} rows × {len(df.columns)} columns")

    # Use most recent 10 years for relevance
    if "fyear" in df.columns:
        max_yr = int(df["fyear"].max())
        df     = df[df["fyear"] >= max_yr - 10].copy()
        print(f"Filtered to {len(df):,} rows ({max_yr-10}–{max_yr})")

    # Industry labels
    if "sic" in df.columns:
        df["industry"] = df["sic"].apply(_assign_industry)
    else:
        print("⚠️  No SIC column — all firms grouped as 'All Companies'")
        df["industry"] = "All Companies"

    # ── Compute ratios (aligned with train_distress_model.py) ──────
    ta   = _col(df, "at",    "total_assets")
    sale = _col(df, "sale",  "revenue")
    ni   = _col(df, "ni",    "net_income")
    act  = _col(df, "act",   "current_assets")
    lct  = _col(df, "lct",   "current_liabilities")
    lt   = _col(df, "lt",    "total_liabilities")
    invt = _col(df, "invt",  "inventory")
    xint = _col(df, "xint",  "interest_expense")
    oi   = _col(df, "oiadp", "operating_income")
    cogs = _col(df, "cogs",  "cost_of_goods_sold")
    che  = _col(df, "che",   "cash")
    rect = _col(df, "rect",  "accounts_receivable")

    # Total debt = long-term + current portion (same as training script)
    dltt       = _col(df, "dltt")
    dlc        = _col(df, "dlc")
    total_debt = dltt.fillna(0) + dlc.fillna(0)
    total_debt[dltt.isna() & dlc.isna()] = np.nan

    # Equity: ceq preferred, seq fallback (same as training script)
    ceq    = _col(df, "ceq")
    seq    = _col(df, "seq")
    equity = ceq.where(ceq.notna(), seq)

    gp = sale - cogs

    df["current_ratio"]     = act   / lct.replace(0, np.nan)
    df["quick_ratio"]       = (act - invt.fillna(0)) / lct.replace(0, np.nan)
    df["cash_ratio"]        = che   / lct.replace(0, np.nan)
    df["gross_margin"]      = gp    / sale.replace(0, np.nan)
    df["net_margin"]        = ni    / sale.replace(0, np.nan)
    df["roa"]               = ni    / ta.replace(0, np.nan)
    df["roe"]               = ni    / equity.replace(0, np.nan)
    df["debt_to_equity"]    = total_debt / equity.replace(0, np.nan)
    df["debt_to_assets"]    = lt    / ta.replace(0, np.nan)
    df["asset_turnover"]    = sale  / ta.replace(0, np.nan)
    df["receivables_days"]  = (rect * 365) / sale.replace(0, np.nan)
    df["interest_coverage"] = oi    / xint.replace(0, np.nan)

    # Clip extreme outliers (5th–95th percentile)
    for feat in FEATURES:
        if feat in df.columns:
            lo = df[feat].quantile(0.05)
            hi = df[feat].quantile(0.95)
            df[feat] = df[feat].clip(lo, hi)

    # ── Compute percentiles per industry ───────────────────────────
    rows          = []
    all_industries = list(df["industry"].unique()) + ["All Companies"]

    for ind in all_industries:
        sub = df if ind == "All Companies" else df[df["industry"] == ind]
        if len(sub) < 30:
            continue

        row = {"industry": ind, "n_firms": len(sub)}
        for feat in FEATURES:
            if feat not in sub.columns:
                continue
            s = sub[feat].dropna()
            if len(s) < 10:
                continue
            row[f"{feat}_p25"]    = round(float(s.quantile(0.25)), 4)
            row[f"{feat}_median"] = round(float(s.median()),       4)
            row[f"{feat}_p75"]    = round(float(s.quantile(0.75)), 4)
        rows.append(row)

    bench_df = pd.DataFrame(rows)

    ASSETS_DIR.mkdir(exist_ok=True)
    bench_df.to_csv(OUTPUT_PATH, index=False)

    print(f"\n✅ Saved {len(bench_df)} industry rows → {OUTPUT_PATH}")
    print("\nIndustry coverage:")
    for _, row in bench_df.iterrows():
        print(f"  {row['industry']:20s}  {row['n_firms']:,} firm-years")

    return bench_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build WRDS-derived industry benchmarks for FinSight"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to Compustat Annual CSV (e.g. data/compustat_annual.csv)",
    )
    args = parser.parse_args()
    build_benchmarks(args.input)
