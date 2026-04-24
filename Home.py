"""
Home.py  (rename from app.py)
==============================
Main launcher. Naming this file Home.py makes Streamlit
display "Home" in the sidebar instead of "app".

HOW TO RUN LOCALLY (update this command):
    streamlit run Home.py

STREAMLIT CLOUD (update your app settings):
    Change "Main file path" from app.py → Home.py
"""

import streamlit as st

st.set_page_config(
    page_title="FinSight",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] * { color: #e0e0e0 !important; }
    .main { background-color: #f8f9fa; }
    h1 { color: #1a1a2e; }
</style>
""", unsafe_allow_html=True)

st.sidebar.image(
    "https://img.icons8.com/fluency/96/000000/financial-analytics.png",
    width=80,
)
st.sidebar.title("FinSight")
st.sidebar.markdown("*Financial Intelligence Platform*")
st.sidebar.divider()

st.sidebar.markdown("""
### 📌 Navigation
Use the **Pages** menu above to navigate:

1. 📂 **Home Upload** — Import your data
2. 💚 **Health Score** — Key ratio dashboard
3. ⚠️ **Risk Detection** — ML distress model
4. 🔍 **Peer Benchmarking** — Compare to competitors
5. ℹ️ **About** — About this app
""")

st.sidebar.divider()
st.sidebar.caption("BA870-AC820 · Spring 2026")

st.title("📊 Welcome to FinSight")
st.markdown("""
> **FinSight** turns raw financial statements into actionable business intelligence —
> no finance degree required.
""")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("📂 Step 1", "Upload Data",  "CSV or Excel")
with col2:
    st.metric("💚 Step 2", "Health Score", "0–100 Rating")
with col3:
    st.metric("⚠️ Step 3", "Risk Scan",    "ML Powered")
with col4:
    st.metric("🔍 Step 4", "Peer Compare", "Live yfinance")

st.divider()
st.info(
    "👈 **Start by uploading your financial data on Page 1.** "
    "Use the sidebar or the Pages menu to navigate."
)
