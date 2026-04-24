"""
utils/data_loader.py
====================
File ingestion, column mapping, and ratio computation.

SUPPORTS TWO FILE FORMATS:
  FORMAT A — Compustat/WRDS vertical export (auto-detected)
  FORMAT B — Standard horizontal export (one row per year)

KEY IMPROVEMENTS vs v1:
  - Zero-safe ratio math (0 is a valid financial value, not "missing")
  - Broader standard column keyword matching for real business exports
  - Broader total_debt parsing (short-term + long-term debt fields)
  - Excel multi-sheet: user picks the sheet instead of auto-guessing
  - compute_ratios_timeseries() for multi-year trend charts
  - 5-year multi-period demo data
"""

import pandas as pd
import numpy as np
import re
from io import BytesIO


# ── Standard internal column names & keyword synonyms ─────────────
STANDARD_COLS = {
    "period": [
        "year", "fiscal year", "fy", "period", "date", "fiscal_year",
        "report date", "reporting period",
    ],
    "current_assets": [
        "current asset", "total current asset", "current assets total",
    ],
    "current_liabilities": [
        "current liab", "total current liab", "current liabilities total",
    ],
    "total_assets": ["total asset"],
    "total_liabilities": ["total liab"],
    "total_equity": [
        "equity", "shareholder", "stockholder", "net asset",
        "owners equity", "book value",
    ],
    "revenue": [
        "revenue", "sales", "net sales", "net revenue", "turnover",
        "sales  net", "total revenue", "gross revenue",
    ],
    "gross_profit": ["gross profit", "gross margin", "gross income"],
    "operating_income": [
        "operating income", "operating profit", "ebit",
        "income from operations", "operating income after depreciation",
        "operating income before depreciation",
    ],
    "net_income": [
        "net income", "net profit", "net earnings", "profit after tax",
        "net income  loss", "pat", "profit for the year",
        "income after tax", "earnings after tax",
    ],
    "ebitda": ["ebitda"],
    # Broad debt matching: capture both LT and ST debt fields
    "total_debt": [
        "total debt", "long term debt", "long-term debt",
        "notes payable", "debt",
    ],
    "short_term_debt": [
        "short term debt", "short-term debt", "current portion",
        "current maturities", "commercial paper",
    ],
    "cash": [
        "cash   equivalent", "cash and cash equiv", "cash  equivalent",
        "cash and equivalents", "cash equivalents", "cash & equivalents",
    ],
    "inventory": ["inventor"],
    "accounts_receivable": [
        "account receivable", "trade receivable",
        "receivables   total", "receivable", "debtors",
    ],
    "cogs": [
        "cost of good", "cost of revenue", "cogs",
        "cost of goods sold", "cost of sales",
    ],
    "interest_expense": ["interest expense", "finance cost", "finance charges"],
}

# ── Compustat exact-label → standard name ─────────────────────────
COMPUSTAT_LABEL_MAP = {
    "cash equivalents":                     "cash",
    "receivables total net":                "accounts_receivable",
    "inventories total":                    "inventory",
    "current assets total":                 "current_assets",
    "total assets":                         "total_assets",
    "total current liabilities":            "current_liabilities",
    "long term debt":                       "total_debt",
    "long term debt total":                 "total_debt",
    "total liabilities":                    "total_liabilities",
    "total shareholders equity":            "total_equity",
    "shareholders equity parent":           "total_equity",
    "sales net":                            "revenue",
    "cost of goods sold":                   "cogs",
    "gross profit":                         "gross_profit",
    "operating income after depreciation":  "operating_income",
    "operating income before depreciation": "operating_income",
    "interest expense":                     "interest_expense",
    "net income loss":                      "net_income",
    "net income":                           "net_income",
}


def _clean(s: str) -> str:
    """Lowercase + collapse non-alphanumeric runs to a single space."""
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _is_compustat(df: pd.DataFrame) -> bool:
    """Detect Compustat vertical format by scanning the first column."""
    if df.shape[1] < 3:
        return False
    col0 = df.iloc[:, 0].dropna().astype(str).str.upper()
    signals = ["NAME:", "TICKER", "TOTAL ASSETS", "FISCAL YEAR",
               "STATEMENT OF FINANCIAL", "SHAREHOLDERS"]
    return sum(1 for s in signals if any(s in v for v in col0)) >= 2


def _parse_compustat(df: pd.DataFrame, year: str = "latest") -> pd.DataFrame:
    """Parse Compustat vertical format → single-row standard DataFrame."""
    year_row_idx = None
    for i, row in df.iterrows():
        if "FISCAL YEAR" in str(row.iloc[0]).upper():
            year_row_idx = i
            break
    if year_row_idx is None:
        raise ValueError("Could not find 'Fiscal Year' row in the file.")

    year_labels = df.iloc[year_row_idx]
    year_cols   = {}
    for col_idx in df.columns:
        val = str(year_labels[col_idx]).strip().replace(" ", "")
        if val.isdigit() and 1990 <= int(val) <= 2030:
            year_cols[val] = col_idx

    if not year_cols:
        raise ValueError("No year columns found in the file.")

    if year == "latest":
        target_col, target_year = None, None
        for yr in sorted(year_cols.keys(), reverse=True):
            col_idx = year_cols[yr]
            n_valid = pd.to_numeric(
                df.iloc[:, list(df.columns).index(col_idx)], errors="coerce"
            ).notna().sum()
            if n_valid > 10:
                target_col, target_year = col_idx, yr
                break
        if target_col is None:
            target_year = sorted(year_cols.keys())[-1]
            target_col  = year_cols[target_year]
    else:
        if year not in year_cols:
            raise ValueError(
                f"Year {year} not available. Options: {sorted(year_cols.keys())}"
            )
        target_col, target_year = year_cols[year], year

    label_to_val = {}
    for i, row in df.iterrows():
        cleaned = _clean(str(row.iloc[0]))
        if not cleaned or cleaned == "nan":
            continue
        try:
            raw = str(df.at[i, target_col]).strip().replace(',', '').replace('$', '').replace(' ', '')
            v = float(raw)
            if not np.isnan(v):
                label_to_val[cleaned] = v
        except (TypeError, ValueError, KeyError):
            pass

    result = {}
    for cleaned_label, std_name in COMPUSTAT_LABEL_MAP.items():
        if std_name not in result and cleaned_label in label_to_val:
            result[std_name] = label_to_val[cleaned_label]
    for cleaned_label, v in label_to_val.items():
        for std_name, keywords in STANDARD_COLS.items():
            if std_name in result:
                continue
            if any(kw in cleaned_label for kw in keywords):
                result[std_name] = v
                break

    if not result:
        raise ValueError(
            "Could not extract financial data. "
            "Please verify this is a valid Compustat/WRDS export."
        )

    out = pd.DataFrame([result])
    out.attrs["source_year"]     = target_year
    out.attrs["available_years"] = sorted(year_cols.keys())
    return out



def _parse_compustat_multiyear(df: pd.DataFrame) -> pd.DataFrame:
    """Parse ALL fiscal years from a Compustat vertical export — one row per year."""
    single = _parse_compustat(df, year='latest')
    available_years = single.attrs.get('available_years', [])
    if len(available_years) <= 1:
        return single
    rows = []
    for yr in available_years:
        try:
            yr_df = _parse_compustat(df, year=yr)
            row = yr_df.iloc[0].to_dict()
            row['period'] = int(yr)
            rows.append(row)
        except Exception:
            pass
    if not rows:
        return single
    return pd.DataFrame(rows).sort_values('period').reset_index(drop=True)


def get_excel_sheet_names(uploaded_file) -> list:
    """
    Return the list of sheet names from an Excel file without fully parsing it.
    Used by Page 1 to show the user a sheet selector.
    """
    try:
        uploaded_file.seek(0)
        xl = pd.ExcelFile(uploaded_file)
        return xl.sheet_names
    except Exception:
        return []


def load_file(uploaded_file, sheet_name: str = None):
    """
    Read CSV or Excel uploaded via Streamlit.

    Parameters
    ----------
    uploaded_file : Streamlit UploadedFile
    sheet_name    : for Excel files, which sheet to parse.
                    If None, the first sheet is used (Compustat detection
                    still runs on the raw header-less read).

    Returns
    -------
    raw_df          : raw DataFrame
    is_compustat    : bool
    mapped_df       : pre-mapped DataFrame (Compustat) or None
    available_years : list of year strings (Compustat only)
    sheet_names     : list of sheet names (Excel only, else [])
    """
    name        = uploaded_file.name.lower()
    sheet_names = []

    if name.endswith(".csv"):
        df_raw = pd.read_csv(uploaded_file, header=None)

    elif name.endswith((".xls", ".xlsx")):
        try:
            uploaded_file.seek(0)
        except Exception:
            pass
        xl          = pd.ExcelFile(uploaded_file)
        sheet_names = xl.sheet_names

        if sheet_name is None:
            # Default to first sheet; caller can re-invoke with a specific sheet
            sheet_name = sheet_names[0]

        df_raw = xl.parse(sheet_name, header=None)

    else:
        raise ValueError(f"Unsupported file type: {uploaded_file.name}")

    df_raw = df_raw.dropna(how="all").reset_index(drop=True)

    if _is_compustat(df_raw):
        compustat_df    = _parse_compustat(df_raw, year="latest")
        available_years = compustat_df.attrs.get("available_years", [])
        return df_raw, True, compustat_df, available_years, sheet_names

    # Standard format — re-read with header row
    try:
        uploaded_file.seek(0)
    except Exception:
        pass

    if name.endswith(".csv"):
        try:
            uploaded_file.seek(0)
        except Exception:
            pass
        df_std = pd.read_csv(uploaded_file)
    else:
        try:
            uploaded_file.seek(0)
        except Exception:
            pass
        df_std = pd.ExcelFile(uploaded_file).parse(sheet_name)

    df_std = df_std.dropna(how="all").dropna(axis=1, how="all")
    return df_std, False, None, [], sheet_names


def auto_map_columns(df: pd.DataFrame) -> dict:
    """Map raw column names → standard names via keyword matching."""
    mapping      = {}
    cleaned_cols = {col: _clean(str(col)) for col in df.columns}
    for std_name, keywords in STANDARD_COLS.items():
        for actual_col, cleaned in cleaned_cols.items():
            if any(kw in cleaned for kw in keywords) and std_name not in mapping:
                mapping[std_name] = actual_col
                break
    return mapping


def apply_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Rename columns per mapping and coerce numeric columns."""
    reverse = {v: k for k, v in mapping.items()}
    mapped  = df[[c for c in df.columns if c in reverse]].copy()
    mapped.rename(columns=reverse, inplace=True)
    for col in mapped.columns:
        if col == "period":
            continue
        mapped[col] = (
            mapped[col].astype(str)
            .str.replace(r"[\$,]", "", regex=True)
            .str.replace(r"\((\d+)\)", r"-\1", regex=True)
            .pipe(pd.to_numeric, errors="coerce")
        )
    return mapped


def validate_mapped_df(mapped: pd.DataFrame) -> tuple:
    REQUIRED = ["total_assets", "revenue", "net_income"]
    missing  = [c for c in REQUIRED if c not in mapped.columns]
    return len(missing) == 0, missing


def compute_ratios(mapped: pd.DataFrame) -> dict:
    """
    Compute 12 key financial ratios from a (possibly single-row) DataFrame.

    ZERO HANDLING:
        Zero is a valid financial value (e.g., zero inventory, zero interest).
        We use `is None` / `np.isnan` checks, NOT truthiness checks.
        Only division-by-zero denominators return None.
    """
    def safe_div(a, b):
        try:
            if b is None or (isinstance(b, float) and np.isnan(b)) or b == 0:
                return None
            if a is None or (isinstance(a, float) and np.isnan(a)):
                return None
            return round(float(a) / float(b), 4)
        except Exception:
            return None

    def val(col):
        if col not in mapped.columns:
            return None
        s = mapped[col].dropna()
        if len(s) == 0:
            return None
        v = float(s.iloc[0])
        return None if np.isnan(v) else v

    ca   = val("current_assets")
    cl   = val("current_liabilities")
    ta   = val("total_assets")
    tl   = val("total_liabilities")
    eq   = val("total_equity")
    rev  = val("revenue")
    gp   = val("gross_profit")
    ni   = val("net_income")
    oi   = val("operating_income")
    ie   = val("interest_expense")
    cash = val("cash")
    ar   = val("accounts_receivable")
    inv  = val("inventory")

    # Total debt: prefer explicit total_debt; if absent, sum long + short term
    debt = val("total_debt")
    if debt is None:
        ltd   = val("long_term_debt")
        std   = val("short_term_debt")
        parts = [x for x in [ltd, std] if x is not None]
        debt  = sum(parts) if parts else None

    # Quick ratio numerator — use is not None to handle genuine zero inventory
    quick_num = ((ca - inv) if (ca is not None and inv is not None) else ca)

    return {
        "current_ratio":     safe_div(ca, cl),
        "quick_ratio":       safe_div(quick_num, cl),
        "cash_ratio":        safe_div(cash, cl),
        "gross_margin":      safe_div(gp, rev),
        "net_margin":        safe_div(ni, rev),
        "roa":               safe_div(ni, ta),
        "roe":               safe_div(ni, eq),
        "debt_to_equity":    safe_div(debt, eq),
        "debt_to_assets":    safe_div(tl, ta),
        "asset_turnover":    safe_div(rev, ta),
        "receivables_days":  safe_div(ar * 365, rev) if ar is not None and rev is not None else None,
        "interest_coverage": safe_div(oi, ie),
    }


def compute_ratios_timeseries(mapped: pd.DataFrame) -> pd.DataFrame:
    """
    Compute ratios for every row (year) in a multi-year DataFrame.
    Returns a DataFrame with one row per year, sorted ascending by period.
    Powers the trend charts on Page 2.
    """
    if len(mapped) == 0:
        return pd.DataFrame()

    rows = []
    for idx, row in mapped.iterrows():
        single = pd.DataFrame([row])
        ratios = compute_ratios(single)
        ratios["period"] = row["period"] if "period" in mapped.columns else idx
        rows.append(ratios)

    ts_df = pd.DataFrame(rows)
    try:
        ts_df["period"] = pd.to_numeric(
            ts_df["period"], errors="coerce"
        ).fillna(ts_df["period"])
        ts_df = ts_df.sort_values("period", ascending=True).reset_index(drop=True)
    except Exception:
        pass

    return ts_df


# ── Sample data (demo mode) — 5 years of fictional company ────────
SAMPLE_DATA = {
    "period":              [2020, 2021, 2022, 2023, 2024],
    "current_assets":      [720_000,  780_000,  820_000,  850_000,  910_000],
    "current_liabilities": [360_000,  390_000,  410_000,  420_000,  445_000],
    "total_assets":        [2_800_000,2_950_000,3_050_000,3_200_000,3_380_000],
    "total_liabilities":   [1_200_000,1_260_000,1_320_000,1_400_000,1_470_000],
    "total_equity":        [1_600_000,1_690_000,1_730_000,1_800_000,1_910_000],
    "revenue":             [3_800_000,4_050_000,4_200_000,4_500_000,4_750_000],
    "gross_profit":        [1_520_000,1_640_000,1_710_000,1_800_000,1_900_000],
    "operating_income":    [  490_000,  530_000,  565_000,  600_000,  640_000],
    "net_income":          [  340_000,  370_000,  395_000,  420_000,  455_000],
    "total_debt":          [  750_000,  800_000,  850_000,  900_000,  940_000],
    "cash":                [  260_000,  285_000,  300_000,  320_000,  345_000],
    "inventory":           [  150_000,  160_000,  168_000,  180_000,  190_000],
    "accounts_receivable": [  330_000,  352_000,  370_000,  390_000,  412_000],
    "interest_expense":    [   62_000,   67_000,   71_000,   75_000,   78_000],
}


def get_sample_df() -> pd.DataFrame:
    """Return 5-year demo DataFrame for testing without a real upload."""
    return pd.DataFrame(SAMPLE_DATA)
