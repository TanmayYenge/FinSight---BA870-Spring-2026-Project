"""
pages/2_Health_Score.py
========================
Page 2: Financial Health Score Dashboard

WHAT THIS PAGE DOES:
    1. Reads ratios + mapped data from st.session_state (set on Page 1)
    2. Lets user pick which year to analyze (if multi-year data uploaded)
    3. Runs the rule-based health scorer (benchmarks from WRDS or defaults)
    4. Shows gauge chart + category breakdown
    5. Shows trend charts across all uploaded years
    6. Shows plain-English insights
    7. Shows benchmark comparison table
    8. Disclaimer at bottom
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.health_scorer import (
    compute_health_score, get_color, get_insight,
    RATIO_LABELS, get_available_industries, is_wrds_benchmarks
)
from utils.data_loader import (
    compute_ratios, compute_ratios_timeseries, get_sample_df,
    _parse_compustat_multiyear,
)

st.set_page_config(page_title="FinSight · Health Score", page_icon="💚", layout="wide")

st.title("💚 Financial Health Score")
st.markdown("Your company's financial health rated 0–100 across 4 dimensions.")

# ── Data source notice ─────────────────────────────────────────────
if is_wrds_benchmarks():
    st.success("📊 Benchmarks loaded from WRDS Compustat historical data (industry-adjusted).")
else:
    st.info("📚 Using academic literature benchmarks (Damodaran 2024 sector averages). "
            "Run `scripts/build_benchmarks.py` on WRDS data for industry-adjusted benchmarks.")

# ── Load data from session state ───────────────────────────────────
mapped_df   = st.session_state.get("mapped_df")
ratios_ss   = st.session_state.get("ratios")

if mapped_df is None and ratios_ss is None:
    st.warning("⚠️ No data loaded yet. Using demo data — go to **Page 1** to upload your own.")
    mapped_df   = get_sample_df()
    ratios_ss   = None   # will be computed below

# ── Industry selector ─────────────────────────────────────────────
available_industries = get_available_industries()
industry_options = ["All Companies"] + available_industries
selected_industry = st.selectbox(
    "🏭 Industry benchmark group:",
    industry_options,
    index=0,
    help="Select your industry for more accurate benchmarking. "
         "Only available after running scripts/build_benchmarks.py on WRDS data.",
)
industry_arg = None if selected_industry == "All Companies" else selected_industry

# ── Year selector (for multi-year uploads) ────────────────────────
selected_ratios = ratios_ss   # default: use what Page 1 computed

if mapped_df is not None and "period" in mapped_df.columns:
    available_years = sorted(
        mapped_df["period"].dropna().unique(),
        reverse=True
    )
    if len(available_years) > 1:
        selected_year = st.selectbox(
            "📅 Analyze year:",
            available_years,
            index=0,   # most recent by default
            help="Select which year's data to use for the health score and KPI cards. "
                 "Trend charts below always show all years."
        )
        df_year      = mapped_df[mapped_df["period"] == selected_year]
        selected_ratios = compute_ratios(df_year)
    elif len(available_years) == 1:
        df_year = mapped_df
        selected_ratios = compute_ratios(df_year)
        st.caption(f"📅 Showing data for year: **{available_years[0]}**")

elif mapped_df is not None:
    selected_ratios = compute_ratios(mapped_df)

if selected_ratios is None:
    st.error("Could not compute ratios. Please check your data on Page 1.")
    st.stop()

# ── Run health scorer ──────────────────────────────────────────────
result       = compute_health_score(selected_ratios, industry=industry_arg)
score        = result["overall_score"]
grade        = result["letter_grade"]
status       = result["status"]
cat_scores   = result["category_scores"]
ratio_scores = result["ratio_scores"]

# ── Section 1: Overall Score ───────────────────────────────────────
st.divider()
col_gauge, col_summary = st.columns([1, 2])

with col_gauge:
    fig_gauge = go.Figure(go.Indicator(
        mode   = "gauge+number+delta",
        value  = score,
        number = {"suffix": "/100", "font": {"size": 40}},
        title  = {"text": f"Overall Health Score<br><b>Grade: {grade}</b>",
                  "font": {"size": 16}},
        gauge  = {
            "axis":    {"range": [0, 100], "tickwidth": 1},
            "bar":     {"color": "#1a1a2e", "thickness": 0.25},
            "bgcolor": "white",
            "steps": [
                {"range": [0,  35],  "color": "#FFCDD2"},
                {"range": [35, 50],  "color": "#FFE0B2"},
                {"range": [50, 65],  "color": "#FFF9C4"},
                {"range": [65, 80],  "color": "#C8E6C9"},
                {"range": [80, 100], "color": "#A5D6A7"},
            ],
            "threshold": {
                "line":      {"color": "#1a1a2e", "width": 4},
                "thickness": 0.75,
                "value":     score,
            },
        }
    ))
    fig_gauge.update_layout(height=300, margin=dict(t=60, b=20, l=30, r=30))
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_summary:
    # Status label
    status_color = {"Healthy": "#4CAF50", "Stable": "#8BC34A", "Watch": "#FFC107",
                    "Caution": "#FF9800", "At Risk": "#F44336"}.get(status, "#9E9E9E")
    st.markdown(f"### Status: <span style='color:{status_color}'>{status}</span>",
                unsafe_allow_html=True)
    st.markdown(result["summary"])
    st.caption(f"Benchmarked against: **{result['benchmark_source']}** "
               f"(Industry: {result['industry_used']})")
    st.divider()

    # Category progress bars
    for cat, cat_score in cat_scores.items():
        pct   = int(cat_score)
        color = "#4CAF50" if cat_score >= 70 else ("#FFC107" if cat_score >= 50 else "#F44336")
        st.markdown(f"""
        <div style="display:flex;align-items:center;margin-bottom:10px;">
            <div style="width:130px;font-weight:600;color:#333">{cat}</div>
            <div style="flex:1;background:#eee;border-radius:8px;height:22px;position:relative;">
                <div style="background:{color};width:{pct}%;height:100%;border-radius:8px;"></div>
            </div>
            <div style="width:50px;text-align:right;font-weight:bold;color:{color}">
                {cat_score:.0f}
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Section 2: Ratio Breakdown Cards ──────────────────────────────
st.divider()
st.subheader("📊 Ratio Breakdown")
st.markdown("Each ratio is scored 0–10 and color-coded: 🟢 Good · 🟡 Watch · 🔴 Risk")

from collections import defaultdict
by_category = defaultdict(list)
for rs in ratio_scores:
    by_category[rs.category].append(rs)

for cat, rs_list in by_category.items():
    st.markdown(f"#### {cat}")
    cols = st.columns(len(rs_list))
    for col, rs in zip(cols, rs_list):
        with col:
            color   = get_color(rs.status)
            if rs.raw_value is None:
                val_str = "N/A"
            elif abs(rs.raw_value) < 10 and any(
                x in rs.name for x in ["margin", "roa", "roe"]
            ):
                val_str = f"{rs.raw_value:.2%}"
            else:
                val_str = f"{rs.raw_value:.2f}"

            bar_w = int(rs.score_0_10 * 10)
            st.markdown(f"""
            <div style="background:white;border-radius:12px;padding:14px;
                        border-left:5px solid {color};
                        box-shadow:0 2px 6px rgba(0,0,0,0.08);margin-bottom:4px;">
                <div style="font-size:0.78em;color:#666;margin-bottom:4px">{rs.label}</div>
                <div style="font-size:1.5em;font-weight:bold;color:{color}">{val_str}</div>
                <div style="font-size:0.7em;color:#888;margin:4px 0">
                    Score: {rs.score_0_10:.1f}/10
                </div>
                <div style="background:#eee;border-radius:4px;height:6px">
                    <div style="background:{color};width:{bar_w}%;height:6px;border-radius:4px"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ── Section 3: Trend Charts ────────────────────────────────────────
st.divider()
st.subheader("📈 Trend Analysis — Is Performance Improving or Declining?")

# Resolve multi-year data for trend charts.
# Compustat files are parsed one year at a time on Page 1, so mapped_df has only 1 row.
# We rebuild the full time series here from raw_df if needed.
_trend_df = st.session_state.get("mapped_df_multiyear")
if _trend_df is None:
    _raw     = st.session_state.get("raw_df")
    _is_comp = st.session_state.get("is_compustat", False)
    if _is_comp and _raw is not None:
        try:
            _trend_df = _parse_compustat_multiyear(_raw)
            st.session_state["mapped_df_multiyear"] = _trend_df
        except Exception:
            _trend_df = mapped_df
    else:
        _trend_df = mapped_df

# Use _trend_df for all trend chart rendering
if _trend_df is not None and "period" in _trend_df.columns and len(_trend_df) > 1:
    mapped_df = _trend_df  # shadow for this section only
    ts_df = compute_ratios_timeseries(mapped_df)

    if len(ts_df) > 0 and "period" in ts_df.columns:
        # Revenue and Net Income — bar charts
        rev_col = "revenue" if "revenue" in mapped_df.columns else None
        ni_col  = "net_income" if "net_income" in mapped_df.columns else None

        c1, c2 = st.columns(2)

        if rev_col:
            with c1:
                fig_rev = px.bar(
                    mapped_df, x="period", y="revenue",
                    title="Revenue Over Time",
                    labels={"revenue": "Revenue ($)", "period": "Year"},
                    color_discrete_sequence=["#2563eb"],
                )
                fig_rev.update_layout(height=280, plot_bgcolor="white",
                                      paper_bgcolor="white")
                st.plotly_chart(fig_rev, use_container_width=True)

        if ni_col:
            with c2:
                fig_ni = px.bar(
                    mapped_df, x="period", y="net_income",
                    title=" Net Income Over Time",
                    labels={"net_income": "Net Income ($)", "period": "Year"},
                    color_discrete_sequence=["#16a34a"],
                )
                fig_ni.update_layout(height=280, plot_bgcolor="white",
                                     paper_bgcolor="white")
                st.plotly_chart(fig_ni, use_container_width=True)

        # Ratio trend charts — line charts with threshold lines
        trend_charts = [
            ("net_margin",     " Net Profit Margin",   0.05,  "5% benchmark",   True),
            ("current_ratio",  " Current Ratio",        1.5,  "1.5 healthy",     True),
            ("debt_to_assets", " Debt-to-Assets Ratio", 0.5,  "0.5 caution",     False),
            ("roa",            " Return on Assets",     0.05,  "5% benchmark",   True),
        ]

        for i in range(0, len(trend_charts), 2):
            row_cols = st.columns(2)
            for j, (ratio_col, title, threshold, thresh_label, hib) in enumerate(
                trend_charts[i:i+2]
            ):
                if ratio_col not in ts_df.columns:
                    continue
                plot_df = ts_df[["period", ratio_col]].dropna()
                if len(plot_df) < 2:
                    continue

                with row_cols[j]:
                    fig = px.line(
                        plot_df, x="period", y=ratio_col,
                        title=title,
                        markers=True,
                        labels={ratio_col: ratio_col.replace("_", " ").title(),
                                "period": "Year"},
                    )
                    # Add threshold reference line
                    line_color = "green" if hib else "orange"
                    fig.add_hline(
                        y=threshold,
                        line_dash="dash",
                        line_color=line_color,
                        annotation_text=thresh_label,
                        annotation_position="bottom right",
                    )
                    fig.update_layout(
                        height=280,
                        plot_bgcolor="white",
                        paper_bgcolor="white",
                    )
                    # Color trace red if declining, green if improving
                    st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Trend charts require multi-year data. Only one year was found in your upload.")
else:
    st.info("Trend charts require multi-year data. Upload a file with multiple years "
            "to see how performance changes over time.")

# ── Section 4: Plain-English Insights ─────────────────────────────
st.divider()
st.subheader("💬 What This Means for Your Business")
st.markdown("Here is what the numbers say in plain language:")

for cat, cat_score in cat_scores.items():
    insight = get_insight(cat, cat_score)
    if insight:
        if cat_score >= 70:
            st.success(insight)
        elif cat_score >= 50:
            st.warning(insight)
        else:
            st.error(insight)

# Overall summary sentence
if score >= 70:
    st.success(f"**Overall:** Your company is in good financial health (score: {score}/100). "
               "Continue monitoring key ratios and maintain current strategies.")
elif score >= 50:
    st.warning(f"**Overall:** Your company shows moderate financial concern (score: {score}/100). "
               "Focus on improving the weaker categories identified above.")
else:
    st.error(f"**Overall:** Your company may be under financial stress (score: {score}/100). "
             "Consider reviewing debt levels, improving profitability, and strengthening liquidity.")

# ── Section 5: Benchmark Comparison Table ─────────────────────────
st.divider()
st.subheader("📋 Your Ratios vs Benchmarks")

bench_rows = []
for rs in ratio_scores:
    if rs.raw_value is None:
        continue
    if abs(rs.raw_value) < 10 and any(x in rs.name for x in ["margin", "roa", "roe"]):
        your_val = f"{rs.raw_value:.1%}"
        lo_val   = f"{rs.benchmark_low:.1%}"
        hi_val   = f"{rs.benchmark_high:.1%}"
    else:
        your_val = f"{rs.raw_value:.2f}"
        lo_val   = f"{rs.benchmark_low:.2f}"
        hi_val   = f"{rs.benchmark_high:.2f}"

    status_emoji = {"good": "🟢 Good", "warning": "🟡 Watch", "danger": "🔴 Risk"}
    bench_rows.append({
        "Metric":           rs.label,
        "Your Value":       your_val,
        "Category":         rs.category,
        "Benchmark Range":  f"{lo_val} – {hi_val}",
        "Status":           status_emoji.get(rs.status, rs.status),
    })

if bench_rows:
    st.dataframe(pd.DataFrame(bench_rows), use_container_width=True, hide_index=True)

# ── Bar Chart: User vs Benchmark ──────────────────────────────────
st.divider()
st.subheader("📊 Your Ratios vs Industry Benchmarks (Chart)")

BENCH_DISPLAY = {
    "Current Ratio":  {"You": selected_ratios.get("current_ratio"),
                       "Benchmark": 1.9},
    "Quick Ratio":    {"You": selected_ratios.get("quick_ratio"),
                       "Benchmark": 1.1},
    "Net Margin":     {"You": selected_ratios.get("net_margin"),
                       "Benchmark": 0.07},
    "ROA":            {"You": selected_ratios.get("roa"),
                       "Benchmark": 0.05},
    "Debt-to-Assets": {"You": selected_ratios.get("debt_to_assets"),
                       "Benchmark": 0.45},
    "Asset Turnover": {"You": selected_ratios.get("asset_turnover"),
                       "Benchmark": 0.85},
}

bench_df = pd.DataFrame(BENCH_DISPLAY).T.reset_index()
bench_df.columns = ["Metric", "Your Company", "Industry Median"]
bench_df = bench_df.dropna()

fig_bar = go.Figure()
fig_bar.add_bar(
    name="Your Company",
    x=bench_df["Metric"],
    y=bench_df["Your Company"],
    marker_color="#1a1a2e",
    text=[f"{v:.2f}" for v in bench_df["Your Company"]],
    textposition="outside",
)
fig_bar.add_bar(
    name="Industry Median",
    x=bench_df["Metric"],
    y=bench_df["Industry Median"],
    marker_color="#90CAF9",
    text=[f"{v:.2f}" for v in bench_df["Industry Median"]],
    textposition="outside",
)
fig_bar.update_layout(
    barmode="group",
    xaxis_title="",
    yaxis_title="Ratio Value",
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    height=400,
    plot_bgcolor="white",
    paper_bgcolor="white",
)
st.plotly_chart(fig_bar, use_container_width=True)
st.caption("Industry medians sourced from academic literature (Damodaran 2024) unless "
           "WRDS-derived benchmarks are loaded.")

# ── Disclaimer ─────────────────────────────────────────────────────
st.divider()
st.caption(
    "⚠️ **Disclaimer:** These scores are based on general financial benchmarks and are "
    "intended for educational and analytical purposes only. "
    "Results may vary significantly by industry, company size, and economic conditions. "
    "Please consult a qualified financial advisor before making any business decisions."
)
