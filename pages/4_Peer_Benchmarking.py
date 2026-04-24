"""
pages/4_Peer_Benchmarking.py
=============================
Page 4: Peer Benchmarking via Live yfinance Data + KMeans Clustering

YEAR SYNC:
    Reads st.session_state["selected_year_ratios"] so it analyses the
    same year that was chosen on Pages 2 and 3.
    Falls back to st.session_state["ratios"] if not set.

FIXES vs v1:
  - Year sync with Pages 2 & 3 via selected_year_ratios session key
  - Comparison table reads from peer_df (full data) not peer_df_clean
  - Fallback static peer snapshot when yfinance is unavailable
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.yfinance_api import (
    get_peer_financials, sector_peer_list, ALL_SECTORS,
)
from models.peer_cluster import cluster_peers, explain_variance, CLUSTER_FEATURES
from utils.data_loader import compute_ratios, get_sample_df

st.set_page_config(page_title="FinSight · Peer Benchmarking", page_icon="🔍", layout="wide")

st.title("🔍 Peer Benchmarking")
st.markdown("""
Compare your company against **live competitors** pulled from Yahoo Finance.
K-Means clustering groups companies with similar financial profiles —
revealing your true financial peers.
""")

# ── Fallback static peer snapshot ─────────────────────────────────
FALLBACK_PEERS = pd.DataFrame({
    "symbol":         ["AAPL", "MSFT", "GOOGL", "META",  "NVDA",  "AMD",  "CRM",   "ORCL"],
    "name":           ["Apple","Microsoft","Alphabet","Meta","NVIDIA","AMD","Salesforce","Oracle"],
    "net_margin":     [0.253,  0.362,  0.239,  0.286,  0.557,  0.058,  0.162,  0.216],
    "roa":            [0.281,  0.172,  0.153,  0.190,  0.435,  0.031,  0.056,  0.108],
    "gross_margin":   [0.458,  0.699,  0.574,  0.811,  0.729,  0.468,  0.763,  0.744],
    "roe":            [1.604,  0.387,  0.264,  0.302,  0.914,  0.043,  0.114,  None],
    "current_ratio":  [1.07,   1.77,   2.10,   2.72,   4.17,   2.49,   1.05,   0.82],
    "debt_to_equity": [1.99,   0.33,   0.06,   0.13,   0.49,   0.05,   0.27,   None],
    "debt_to_assets": [0.32,   0.44,   0.12,   0.13,   0.23,   0.10,   0.17,   0.58],
    "asset_turnover": [1.11,   0.47,   0.64,   0.66,   0.78,   0.53,   0.34,   0.50],
}).set_index("symbol")

# ── Load ratios — same year as Pages 2 & 3 ────────────────────────
user_ratios   = (
    st.session_state.get("selected_year_ratios")
    or st.session_state.get("ratios")
)
selected_year = st.session_state.get("selected_year")

if selected_year:
    st.caption(f"📅 Analysing year: **{selected_year}** (selected on Page 2)")

if user_ratios is None:
    st.info("ℹ️ No data uploaded — using demo company. Go to **Page 1** to use your own data.")
    user_ratios = compute_ratios(get_sample_df())

# ── Sidebar controls ───────────────────────────────────────────────
st.sidebar.header("⚙️ Peer Settings")
selected_sector = st.sidebar.selectbox("Choose Sector", ALL_SECTORS, index=0)
n_peers    = st.sidebar.slider("Number of Peers", 4, 10, 6)
n_clusters = st.sidebar.slider("Number of Clusters (K)", 2, 5, 3,
                                help="K-Means groups companies into this many clusters.")
metric_x = st.sidebar.selectbox("X-axis Metric", CLUSTER_FEATURES, index=1)
metric_y = st.sidebar.selectbox("Y-axis Metric", CLUSTER_FEATURES, index=2)

# ── Fetch peer data ────────────────────────────────────────────────
peer_symbols = sector_peer_list(selected_sector, n=n_peers)
use_fallback = False

with st.spinner(f"📡 Fetching live data for {n_peers} {selected_sector} peers..."):
    peer_df = get_peer_financials(peer_symbols)

if peer_df.empty:
    st.warning(
        "⚠️ Could not fetch live peer data. Using built-in snapshot for demo."
    )
    available    = [s for s in peer_symbols if s in FALLBACK_PEERS.index]
    peer_df      = FALLBACK_PEERS.loc[available] if available else FALLBACK_PEERS
    use_fallback = True
else:
    st.success(f"✅ Live data loaded for **{len(peer_df)}** peers in **{selected_sector}**.")

if use_fallback:
    st.caption("📦 Built-in peer snapshot. Live data replaces this automatically when available.")

# ── Clustering ─────────────────────────────────────────────────────
avail_feats   = [f for f in CLUSTER_FEATURES if f in peer_df.columns]
peer_df_clean = peer_df[avail_feats].dropna(thresh=int(len(avail_feats) * 0.6))

if len(peer_df_clean) < 2:
    st.warning("Not enough peer data. Try a different sector.")
    st.stop()

with st.spinner("Running K-Means clustering..."):
    cluster_result = cluster_peers(peer_df_clean, user_ratios, k=n_clusters)

# ── PCA scatter ────────────────────────────────────────────────────
st.divider()
st.subheader("🗺️ Financial Peer Map (PCA Projection)")
st.markdown(explain_variance(cluster_result["pca_variance"]))

df_plot = cluster_result["df_with_clusters"].copy()
df_plot.index.name = "ticker"
df_plot = df_plot.reset_index()
df_plot["Cluster Name"] = [
    cluster_result["cluster_names"].get(int(c), "Unknown")
    for c in df_plot["_cluster"]
]
df_plot["Is User"] = df_plot["ticker"] == "YOUR_COMPANY"

name_map = peer_df["name"].to_dict() if "name" in peer_df.columns else {}
df_plot["Company Name"] = df_plot["ticker"].map(name_map).fillna(df_plot["ticker"])
df_plot.loc[df_plot["ticker"] == "YOUR_COMPANY", "Company Name"] = "⭐ Your Company"

PALETTE = ["#1a1a2e", "#e94560", "#0f3460", "#533483", "#2d6a4f"]

fig_scatter = go.Figure()
for cid, cname in cluster_result["cluster_names"].items():
    mask = (df_plot["_cluster"] == cid) & (df_plot["ticker"] != "YOUR_COMPANY")
    sub  = df_plot[mask]
    if sub.empty: continue
    fig_scatter.add_trace(go.Scatter(
        x=sub["_pca_x"], y=sub["_pca_y"],
        mode="markers+text",
        name=f"Cluster {cid+1}: {cname}",
        text=sub["ticker"],
        textposition="top center",
        marker=dict(size=12, color=PALETTE[cid % len(PALETTE)], opacity=0.85),
        hovertemplate=(
            "<b>%{text}</b><br>" +
            "<br>".join([f"{f}: %{{customdata[{i}]:.3f}}"
                         for i, f in enumerate(avail_feats)]) +
            "<extra></extra>"
        ),
        customdata=sub[[f for f in avail_feats if f in sub.columns]].values,
    ))

user_row = df_plot[df_plot["ticker"] == "YOUR_COMPANY"]
if not user_row.empty:
    fig_scatter.add_trace(go.Scatter(
        x=user_row["_pca_x"], y=user_row["_pca_y"],
        mode="markers+text",
        name="⭐ Your Company",
        text=["YOUR CO."],
        textposition="top center",
        marker=dict(size=22, color="#FFD700", symbol="star",
                    line=dict(color="#333", width=2)),
        hovertemplate="<b>Your Company</b><extra></extra>",
    ))

fig_scatter.update_layout(
    xaxis_title="PCA Component 1",
    yaxis_title="PCA Component 2",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=-0.25),
    plot_bgcolor="#f8f9fa",
    paper_bgcolor="white",
    hovermode="closest",
)
st.plotly_chart(fig_scatter, use_container_width=True)

# ── Peer group cards ───────────────────────────────────────────────
st.divider()
st.subheader("📦 Your Peer Group")
user_cluster      = cluster_result["user_cluster"]
user_cluster_name = cluster_result["cluster_names"][user_cluster]

st.markdown(f"""
> ⭐ Your company was placed in **Cluster {user_cluster+1}: {user_cluster_name}**
""")

same_cluster = df_plot[
    (df_plot["_cluster"] == user_cluster) & (df_plot["ticker"] != "YOUR_COMPANY")
]
if same_cluster.empty:
    st.info("Your company is the only member of this cluster — a unique financial profile!")
else:
    peer_names = same_cluster[["ticker", "Company Name"]].to_dict("records")
    cols       = st.columns(min(len(peer_names), 4))
    for i, p in enumerate(peer_names):
        with cols[i % 4]:
            st.markdown(f"""
            <div style="background:white;border-radius:10px;padding:12px;
                        border-left:4px solid #1a1a2e;margin-bottom:8px;
                        box-shadow:0 1px 4px rgba(0,0,0,0.08)">
                <strong>{p['ticker']}</strong><br>
                <small style="color:#666">{p['Company Name']}</small>
            </div>
            """, unsafe_allow_html=True)

# ── Full comparison table ──────────────────────────────────────────
st.divider()
st.subheader("📊 Full Peer Comparison Table")

display_metrics = [
    m for m in [
        "net_margin", "roa", "roe", "gross_margin",
        "current_ratio", "debt_to_assets", "debt_to_equity", "asset_turnover",
    ]
    if m in peer_df.columns or m in (user_ratios or {})
]

sort_metric = st.selectbox(
    "Sort by:",
    options=display_metrics,
    format_func=lambda x: x.replace("_", " ").title(),
)

user_row_data = {m: user_ratios.get(m) for m in display_metrics}
user_row_data["Company Name"] = "⭐ Your Company"
user_row_data["Cluster"]      = f"Cluster {user_cluster + 1}"

rows = [user_row_data]
for ticker in peer_df_clean.index:
    row = {
        m: (float(peer_df.loc[ticker, m])
            if ticker in peer_df.index and m in peer_df.columns and
               pd.notna(peer_df.loc[ticker, m])
            else None)
        for m in display_metrics
    }
    row["Company Name"] = name_map.get(ticker, ticker)
    cid_arr = df_plot.loc[df_plot["ticker"] == ticker, "_cluster"].values
    row["Cluster"] = f"Cluster {int(cid_arr[0])+1}" if len(cid_arr) > 0 else "?"
    rows.append(row)

table_df = pd.DataFrame(rows)
if sort_metric in table_df.columns:
    table_df = table_df.sort_values(sort_metric, ascending=False, na_position="last")

pct_cols = ["net_margin", "roa", "roe", "gross_margin"]

def fmt_cell(val, col):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:.1%}" if col in pct_cols else f"{val:.2f}"

styled = pd.DataFrame({
    "Company": table_df["Company Name"],
    "Cluster": table_df["Cluster"],
    **{col.replace("_", " ").title():
       table_df[col].apply(lambda v: fmt_cell(v, col))
       for col in display_metrics if col in table_df.columns}
})
st.dataframe(styled, use_container_width=True, hide_index=True)

# ── Direct metric scatter ──────────────────────────────────────────
st.divider()
st.subheader(
    f"📈 {metric_x.replace('_',' ').title()} vs {metric_y.replace('_',' ').title()}"
)

fig2 = go.Figure()
for cid, cname in cluster_result["cluster_names"].items():
    mask = (df_plot["_cluster"] == cid) & (df_plot["ticker"] != "YOUR_COMPANY")
    sub  = df_plot[mask]
    if sub.empty: continue

    x_vals, y_vals, tickers = [], [], []
    for t in sub["ticker"].values:
        if t not in peer_df.index: continue
        xv = peer_df.loc[t, metric_x] if metric_x in peer_df.columns else np.nan
        yv = peer_df.loc[t, metric_y] if metric_y in peer_df.columns else np.nan
        if pd.notna(xv) and pd.notna(yv):
            x_vals.append(float(xv)); y_vals.append(float(yv)); tickers.append(t)

    if x_vals:
        fig2.add_trace(go.Scatter(
            x=x_vals, y=y_vals,
            mode="markers+text",
            text=tickers, textposition="top center",
            name=f"Cluster {cid+1}: {cname}",
            marker=dict(size=12, color=PALETTE[cid % len(PALETTE)], opacity=0.85),
        ))

ux = user_ratios.get(metric_x)
uy = user_ratios.get(metric_y)
if ux is not None and uy is not None:
    fig2.add_trace(go.Scatter(
        x=[ux], y=[uy],
        mode="markers+text", text=["YOUR CO."],
        textposition="top center", name="⭐ Your Company",
        marker=dict(size=22, color="#FFD700", symbol="star",
                    line=dict(color="#333", width=2)),
    ))

fig2.update_layout(
    xaxis_title=metric_x.replace("_", " ").title(),
    yaxis_title=metric_y.replace("_", " ").title(),
    height=440,
    plot_bgcolor="#f8f9fa",
    paper_bgcolor="white",
    legend=dict(orientation="h", yanchor="bottom", y=-0.25),
)
st.plotly_chart(fig2, use_container_width=True)

data_src = "Built-in peer snapshot" if use_fallback else "Yahoo Finance via yfinance (refreshed hourly)"
st.caption(f"Data source: {data_src}")
