"""
pages/3_Risk_Detection.py
==========================
Page 3: Financial Distress & Earnings Manipulation Detection

YEAR SYNC:
    Reads st.session_state["selected_year_ratios"] so it always
    analyses the same year chosen on Page 2.
    Falls back to st.session_state["ratios"] if not set.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.risk_model import predict_distress, is_wrds_model, get_model_metadata
from utils.data_loader import compute_ratios, get_sample_df

st.set_page_config(page_title="FinSight · Risk Detection", page_icon="⚠️", layout="wide")

st.title("⚠️ Risk & Distress Detection")
st.markdown("""
Three independent risk layers are applied to your financial data —
a machine learning classifier, the Altman Z-Score, and a Beneish-style
earnings red-flag indicator.
""")

# ── Model source banner ────────────────────────────────────────────
meta = get_model_metadata()

if is_wrds_model():
    detail_parts = [f"Source: {meta.get('source', 'WRDS Compustat')}"]
    if meta.get("time_split"):
        ts = meta["time_split"]
        detail_parts.append(
            f"Split: train {ts.get('train','≤2017')} · "
            f"val {ts.get('val','2018-19')} · "
            f"test {ts.get('test','≥2020')}"
        )
    if meta.get("test_auc"):
        detail_parts.append(f"Test ROC-AUC: {meta['test_auc']:.4f}")
    if meta.get("training_rows"):
        detail_parts.append(f"Training rows: {meta['training_rows']:,}")

    st.success(
        "🤖 **Random Forest trained offline on WRDS Compustat Annual Fundamentals.**  \n"
        + "  |  ".join(detail_parts)
    )
else:
    st.warning(
        "⚠️ **Demo mode:** Using a synthetic fallback model.  \n"
        "For academic credibility, run `scripts/train_distress_model.py` on your "
        "WRDS Compustat data to generate `assets/rf_pipeline.pkl`."
    )

# ── Load ratios — prefer the selected year set by Page 2 ──────────
# This ensures all three analysis pages show the same year.
ratios = (
    st.session_state.get("selected_year_ratios")
    or st.session_state.get("ratios")
)

selected_year = st.session_state.get("selected_year")
if selected_year:
    st.caption(f"📅 Analysing year: **{selected_year}** (selected on Page 2)")

if ratios is None:
    st.info("ℹ️ No data loaded — using demo data. Upload your own on **Page 1**.")
    ratios = compute_ratios(get_sample_df())

# ── Run risk models ────────────────────────────────────────────────
with st.spinner("Running risk models..."):
    risk = predict_distress(ratios)

# ── Overall risk banner ────────────────────────────────────────────
risk_colors = {"Low": "#4CAF50", "Moderate": "#FFC107", "High": "#F44336"}
risk_icons  = {"Low": "✅",      "Moderate": "⚠️",       "High": "🔴"}
overall     = risk["overall_risk"]
color       = risk_colors[overall]

st.markdown(f"""
<div style="background:{color}20;border:2px solid {color};border-radius:14px;
            padding:20px;text-align:center;margin-bottom:20px;">
    <div style="font-size:2.5em">{risk_icons[overall]}</div>
    <div style="font-size:1.6em;font-weight:bold;color:{color}">
        Overall Risk: {overall}
    </div>
    <div style="color:#555;margin-top:6px">
        Based on Random Forest ML model, Altman Z-Score, and Beneish M-Score indicators
    </div>
</div>
""", unsafe_allow_html=True)

# ── Three model cards ──────────────────────────────────────────────
st.subheader("🔬 Model Results")
c1, c2, c3 = st.columns(3)

with c1:
    rf_pct   = int(risk["rf_prob"] * 100)
    rf_color = risk_colors[risk["rf_risk_level"]]
    st.markdown(f"""
    <div style="background:white;border-radius:12px;padding:20px;
                border-top:5px solid {rf_color};box-shadow:0 2px 8px rgba(0,0,0,0.08)">
        <div style="font-size:0.85em;color:#666;font-weight:600">🤖 RANDOM FOREST ML</div>
        <div style="font-size:2.2em;font-weight:bold;color:{rf_color}">{rf_pct}%</div>
        <div style="color:#555">Distress Probability</div>
        <div style="background:#eee;border-radius:6px;height:10px;margin-top:10px">
            <div style="background:{rf_color};width:{rf_pct}%;height:10px;border-radius:6px"></div>
        </div>
        <div style="margin-top:10px;font-size:0.9em">
            Risk Level: <strong style="color:{rf_color}">{risk["rf_risk_level"]}</strong>
        </div>
        <div style="margin-top:8px;font-size:0.75em;color:#888">
            {risk["model_source"]}
        </div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    az       = risk["altman_z"]
    az_color = {"Safe": "#4CAF50", "Grey": "#FFC107", "Distress": "#F44336"}[risk["altman_zone"]]
    st.markdown(f"""
    <div style="background:white;border-radius:12px;padding:20px;
                border-top:5px solid {az_color};box-shadow:0 2px 8px rgba(0,0,0,0.08)">
        <div style="font-size:0.85em;color:#666;font-weight:600">📐 ALTMAN Z-SCORE</div>
        <div style="font-size:2.2em;font-weight:bold;color:{az_color}">{az:.2f}</div>
        <div style="color:#555">Z-Score (&gt;2.99 = Safe)</div>
        <div style="margin-top:10px">
            <span style="background:{az_color}20;color:{az_color};
                         padding:4px 12px;border-radius:20px;font-weight:bold;font-size:0.9em">
                Zone: {risk["altman_zone"]}
            </span>
        </div>
        <div style="margin-top:10px;font-size:0.75em;color:#888">
            Safe &gt;2.99 · Grey 1.81–2.99 · Distress &lt;1.81
        </div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    bm       = risk["beneish_m"]
    bm_color = "#FFC107" if risk["beneish_flag"] else "#4CAF50"
    bm_label = "⚠️ Red Flags Detected" if risk["beneish_flag"] else "✅ No Red Flags"
    st.markdown(f"""
    <div style="background:white;border-radius:12px;padding:20px;
                border-top:5px solid {bm_color};box-shadow:0 2px 8px rgba(0,0,0,0.08)">
        <div style="font-size:0.85em;color:#666;font-weight:600">🕵️ BENEISH M-SCORE</div>
        <div style="font-size:2.2em;font-weight:bold;color:{bm_color}">{bm:.2f}</div>
        <div style="color:#555">M-Score (&gt;−1.78 = Risk)</div>
        <div style="margin-top:10px">
            <span style="background:{bm_color}20;color:{bm_color};
                         padding:4px 10px;border-radius:20px;font-weight:bold;font-size:0.85em">
                {bm_label}
            </span>
        </div>
        <div style="margin-top:10px;font-size:0.75em;color:#888">
            Single-period proxy — detects accrual-based earnings irregularities
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Radar chart ────────────────────────────────────────────────────
st.divider()
st.subheader("🕸️ Risk Radar")
st.markdown("Outer = safer · Inner = riskier")

def safe_score(val, low_risk, high_risk, higher_is_safer=True):
    if val is None: return 0.5
    if higher_is_safer:
        return float(np.clip(
            (val - high_risk) / (low_risk - high_risk + 1e-9) + 1, 0, 1
        ))
    return float(np.clip(
        (high_risk - val) / (high_risk - low_risk + 1e-9), 0, 1
    ))

radar_dims = {
    "Liquidity":     safe_score(ratios.get("current_ratio"),      0.8, 2.0, True),
    "Profitability": safe_score(ratios.get("net_margin"),         -0.1, 0.1, True),
    "Leverage":      safe_score(ratios.get("debt_to_assets"),      0.7, 0.3, False),
    "Solvency":      safe_score(ratios.get("interest_coverage"),   0.5, 4.0, True),
    "Cash Coverage": safe_score(ratios.get("cash_ratio"),          0.1, 0.8, True),
}
cats   = list(radar_dims.keys()) + [list(radar_dims.keys())[0]]
values = list(radar_dims.values()) + [list(radar_dims.values())[0]]

fig_radar = go.Figure()
fig_radar.add_trace(go.Scatterpolar(
    r=values, theta=cats, fill="toself",
    fillcolor="rgba(26,26,46,0.15)",
    line=dict(color="#1a1a2e", width=2),
    name="Your Company",
))
fig_radar.add_trace(go.Scatterpolar(
    r=[0.7]*len(cats), theta=cats, fill="toself",
    fillcolor="rgba(76,175,80,0.08)",
    line=dict(color="#4CAF50", width=1, dash="dot"),
    name="Healthy Benchmark",
))
fig_radar.update_layout(
    polar=dict(radialaxis=dict(
        visible=True, range=[0, 1],
        tickvals=[0.25, 0.5, 0.75],
        ticktext=["High Risk", "Moderate", "Low Risk"],
    )),
    legend=dict(orientation="h", yanchor="bottom", y=-0.15),
    height=420,
)
st.plotly_chart(fig_radar, use_container_width=True)

# ── Risk flags ─────────────────────────────────────────────────────
st.divider()
st.subheader("🚩 Specific Risk Flags")
for flag in risk["risk_flags"]:
    if   flag.startswith("✅"): st.success(flag)
    elif flag.startswith("🔴"): st.error(flag)
    else:                       st.warning(flag)

# ── Feature importance ─────────────────────────────────────────────
st.divider()
st.subheader("🔍 What's Driving the ML Model?")
st.markdown(
    "The Random Forest assigns **importance scores** to each ratio — "
    "showing which inputs most influenced the distress prediction."
)

# Use stored feature importance from training metrics if available (more stable)
saved_imp = meta.get("feat_imp", {})
feat_imp  = saved_imp if saved_imp else risk["feature_importance"]

feat_df = (
    pd.DataFrame(list(feat_imp.items()), columns=["Ratio", "Importance (%)"])
    .sort_values("Importance (%)", ascending=True)
)
feat_df["Ratio"] = feat_df["Ratio"].str.replace("_", " ").str.title()

fig_feat = go.Figure(go.Bar(
    x=feat_df["Importance (%)"],
    y=feat_df["Ratio"],
    orientation="h",
    marker_color="#1a1a2e",
    text=[f"{v:.1f}%" for v in feat_df["Importance (%)"]],
    textposition="outside",
))
fig_feat.update_layout(
    xaxis_title="Feature Importance (%)",
    height=350,
    plot_bgcolor="white",
    paper_bgcolor="white",
    margin=dict(l=10, r=40, t=10, b=40),
)
st.plotly_chart(fig_feat, use_container_width=True)
st.caption("Importance = how much each ratio reduces prediction uncertainty in the Random Forest.")

# ── Educational expander ───────────────────────────────────────────
with st.expander("📚 How Does Each Model Work?"):
    st.markdown(f"""
**🤖 Random Forest Classifier**
Builds {300 if is_wrds_model() else 100} decision trees on subsets of training data,
aggregates their votes into a probability estimate.
{f"Trained on **{meta.get('train_rows') or '?'}** WRDS Compustat firm-years using a time-based split." if is_wrds_model() else "Demo fallback — synthetic data."}
Label: *{meta.get('label', 'next-year net income < 0')}*

**📐 Altman Z-Score (1968)**
Classic 5-ratio formula: `Z = 1.2·(WC/TA) + 1.4·(RE/TA) + 3.3·(EBIT/TA) + 0.6·(MVE/BVD) + 1.0·(S/TA)`
Originally achieved ~95% accuracy predicting bankruptcies 1 year ahead.

**🕵️ Beneish M-Score (1999, simplified)**
Detects earnings manipulation via 8 accrual-based signals.
M > −1.78 suggests possible irregularities.
*Note: full calculation requires two consecutive years; we use single-period proxies.*
    """)
