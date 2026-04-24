"""
pages/1_Home_Upload.py
======================
Page 1: Upload & Map Financial Data

Supports two formats:
  - Compustat/WRDS vertical export — auto-detected
  - Standard horizontal business export — column mapping UI

SESSION STATE STORED HERE:
    raw_df               — original uploaded DataFrame
    mapped_df            — standardised column-named DataFrame
    ratios               — most-recent-year ratio dict (default for other pages)
    year_ratios          — dict of {year: ratios_dict} for all uploaded years
    selected_year        — the year currently chosen on Page 2 (synced across pages)
    selected_year_ratios — ratio dict for the selected year
    data_ready           — bool: all required fields mapped
    is_compustat         — bool: was a Compustat file detected
"""

import streamlit as st
import pandas as pd
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import (
    load_file, auto_map_columns, apply_mapping,
    validate_mapped_df, compute_ratios, compute_ratios_timeseries,
    get_sample_df, get_excel_sheet_names,
    STANDARD_COLS, _parse_compustat,
)

st.set_page_config(page_title="FinSight · Upload", page_icon="📂", layout="wide")

st.title("📂 Step 1: Upload Your Financial Data")
st.markdown("""
Upload your company's financial statements as a **CSV or Excel file**.
FinSight automatically detects Compustat/WRDS exports and handles both formats.
""")

# ── Demo mode ──────────────────────────────────────────────────────
use_demo = st.toggle("🎲 Use Sample Data (Demo Mode)", value=False)
if use_demo:
    st.info("Using a fictional 5-year manufacturing company as demo data.")

st.divider()

# ── State variables ────────────────────────────────────────────────
raw_df         = None
is_compustat   = False
mapped_df      = None
available_years = []
sheet_names    = []

# ── File upload ────────────────────────────────────────────────────
st.subheader("1️⃣ Upload Your File")

if use_demo:
    mapped_df = get_sample_df()
    st.success("✅ Sample data loaded!")

else:
    uploaded_file = st.file_uploader(
        "Drag and drop your financial statement here",
        type=["csv", "xlsx", "xls"],
        help="Accepts CSV or Excel. Compustat/WRDS exports are auto-detected.",
    )

    if uploaded_file:
        # ── Excel: offer sheet selector BEFORE full parse ──────────
        selected_sheet = None
        if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
            sheet_names = get_excel_sheet_names(uploaded_file)
            if len(sheet_names) > 1:
                st.info(f"📋 This workbook has **{len(sheet_names)} sheets**. "
                        "Please select the sheet containing your financial data.")
                selected_sheet = st.selectbox(
                    "Select sheet:",
                    options=sheet_names,
                    index=0,
                    key="sheet_selector",
                )
            else:
                selected_sheet = sheet_names[0] if sheet_names else None

        with st.spinner("Reading and detecting file format..."):
            try:
                raw_df, is_compustat, compustat_df, available_years, _ = load_file(
                    uploaded_file, sheet_name=selected_sheet
                )
            except Exception as exc:
                st.error(f"❌ Could not read file: {exc}")
                st.stop()

        if is_compustat:
            st.success(f"✅ **Compustat/WRDS format detected** — {uploaded_file.name}")
            st.info(f"📅 Available fiscal years: **{', '.join(available_years)}**  \n"
                    "Showing most recent year with data.")

            if len(available_years) > 1:
                yr_choice = st.selectbox(
                    "Select fiscal year to analyse:",
                    options=sorted(available_years, reverse=True),
                    index=0,
                )
                if yr_choice != compustat_df.attrs.get("source_year"):
                    compustat_df = _parse_compustat(raw_df, year=yr_choice)
            mapped_df = compustat_df

        else:
            st.success(
                f"✅ Standard format detected — {uploaded_file.name}  "
                f"({raw_df.shape[0]} rows × {raw_df.shape[1]} columns)"
            )

# ── Column mapping (standard format only) ─────────────────────────
if mapped_df is None and raw_df is not None and not is_compustat:
    st.divider()
    st.subheader("2️⃣ Column Mapping")
    st.info(
        "💡 FinSight has tried to auto-detect your columns. "
        "Review and correct any mismatches before continuing."
    )

    auto_map = auto_map_columns(raw_df)
    all_cols = ["(not available)"] + list(raw_df.columns)
    user_map = {}
    std_names = list(STANDARD_COLS.keys())

    for i in range(0, len(std_names), 3):
        row_cols = st.columns(3)
        for j, std_name in enumerate(std_names[i:i+3]):
            with row_cols[j]:
                auto_val = auto_map.get(std_name, "(not available)")
                selected = st.selectbox(
                    std_name.replace("_", " ").title(),
                    options=all_cols,
                    index=all_cols.index(auto_val) if auto_val in all_cols else 0,
                    key=f"map_{std_name}",
                )
                if selected != "(not available)":
                    user_map[std_name] = selected

    mapped_df = apply_mapping(raw_df, user_map)

elif is_compustat:
    st.divider()
    st.subheader("2️⃣ Column Mapping")
    st.success("✅ Compustat format — columns mapped automatically.")

# ── Data preview & ratio computation ──────────────────────────────
if mapped_df is not None:
    st.divider()
    st.subheader("3️⃣ Data Preview")

    is_valid, missing = validate_mapped_df(mapped_df)

    if not is_valid:
        st.warning(
            f"⚠️ Missing required columns: **{', '.join(missing)}**. "
            "Please map these above to continue."
        )
    else:
        st.success("✅ All required fields found!")

    with st.expander("📋 View Mapped Data", expanded=True):
        num_cols = mapped_df.select_dtypes("number").columns
        fmt      = {col: "{:,.0f}" for col in num_cols}
        try:
            st.dataframe(mapped_df.style.format(fmt), use_container_width=True)
        except Exception:
            st.dataframe(mapped_df, use_container_width=True)

    # ── Compute ratios ─────────────────────────────────────────────
    st.divider()
    st.subheader("4️⃣ Computed Financial Ratios")
    st.markdown("Based on your data, here are the 12 key ratios used across the app:")

    ratios = compute_ratios(mapped_df)

    def fmt_ratio(k, v):
        if v is None: return "N/A"
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return "N/A"
        if any(x in k for x in ["margin", "roa", "roe"]):
            return f"{fv:.2%}"
        return f"{fv:.2f}"

    ratio_cols = st.columns(4)
    for idx, (k, v) in enumerate(ratios.items()):
        with ratio_cols[idx % 4]:
            label     = k.replace("_", " ").title()
            value_str = fmt_ratio(k, v)
            color     = "#4CAF50" if v is not None else "#9E9E9E"
            st.markdown(f"""
            <div style="background:white;border-radius:10px;padding:12px;
                        border-left:4px solid {color};margin-bottom:8px;
                        box-shadow:0 1px 4px rgba(0,0,0,0.08)">
                <small style="color:#666">{label}</small><br>
                <strong style="font-size:1.2em">{value_str}</strong>
            </div>
            """, unsafe_allow_html=True)

    # ── Build year-to-ratios lookup for cross-page year sync ───────
    year_ratios = {}
    if "period" in mapped_df.columns:
        ts_df = compute_ratios_timeseries(mapped_df)
        for _, row in ts_df.iterrows():
            yr = row.get("period")
            if yr is not None:
                year_ratios[yr] = {
                    k: v for k, v in row.items() if k != "period"
                }

    # ── Save to session state ──────────────────────────────────────
    st.session_state["raw_df"]               = raw_df
    st.session_state["mapped_df"]            = mapped_df
    st.session_state["ratios"]               = ratios
    st.session_state["year_ratios"]          = year_ratios
    st.session_state["data_ready"]           = is_valid
    st.session_state["is_compustat"]         = is_compustat
    # Initialise selected_year to most recent if not already set
    if "selected_year" not in st.session_state or not year_ratios:
        if "period" in mapped_df.columns and len(mapped_df) > 0:
            most_recent = sorted(mapped_df["period"].dropna().unique())[-1]
            st.session_state["selected_year"]       = most_recent
            st.session_state["selected_year_ratios"] = ratios
        else:
            st.session_state["selected_year"]        = None
            st.session_state["selected_year_ratios"] = ratios

    st.divider()
    if is_valid:
        st.success("🎉 Your data is ready! Navigate to **Page 2 — Health Score** to see your results.")
        st.balloons()
    else:
        st.info("Complete the column mapping above, then continue to the next page.")

elif not use_demo:
    st.info("👆 Upload a file above, or turn on **Demo Mode** to explore with sample data.")

    with st.expander("📖 What file formats are supported?"):
        st.markdown("""
        **Compustat / WRDS Export (auto-detected ✅)**
        Row labels in column A, fiscal years across columns.
        Years are automatically detected — you pick which year to analyse.

        **Standard Accounting Export**
        One row per year, any column names.
        Export from QuickBooks, Excel, SAP, or any accounting software.
        Multi-sheet Excel workbooks: you will be asked to choose the sheet.

        **Minimum required fields:**
        Total Assets · Revenue · Net Income
        """)
