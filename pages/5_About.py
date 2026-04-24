"""
pages/5_About.py
=================
About page — describes the app, its purpose, methodology, and team.
"""

import streamlit as st

st.set_page_config(page_title="FinSight · About", page_icon="ℹ️", layout="wide")

st.title("ℹ️ About FinSight")
st.markdown("*Financial Intelligence Platform — BA870/AC820 Spring 2026*")

st.divider()

# ── What is FinSight ───────────────────────────────────────────────
st.subheader("📊 What is FinSight?")
st.markdown("""
**FinSight** is a multi-page financial analytics web application built with Python and Streamlit.
It transforms raw financial statements into clear, visual, and actionable business intelligence —
designed specifically for **non-technical business users** who want to understand their company's
financial health without needing a finance degree or data science background.

The app accepts uploaded financial data in CSV or Excel format and automatically processes it
through four analytical modules: a financial health assessment, a machine learning distress
detection engine, and a live peer benchmarking comparison against real market competitors.
""")

st.divider()

# ── Why we built it ────────────────────────────────────────────────
st.subheader("💡 Why We Built This")
st.markdown("""
Most financial analytics tools are built for professional analysts — they require technical
knowledge, expensive software licences, or direct access to proprietary databases.
Small and medium-sized businesses, students, and non-finance stakeholders are often left out.

We built FinSight to bridge that gap. The core idea is simple:

> *A business owner should be able to upload their financial statements and immediately
> understand how healthy their company is, what risks they face, and how they compare to competitors —
> all without writing a single line of code or understanding a single formula.*

This project was developed as part of the **BA870/AC820: Financial & Accounting Analytics**
course at **Boston University Questrom School of Business**, under the supervision of
Professor Peter Wysocki.
""")

st.divider()

# ── How it works ───────────────────────────────────────────────────
st.subheader("⚙️ How It Works")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown("""
    **📂 Step 1 — Upload**

    Upload a CSV or Excel financial statement.
    FinSight auto-detects Compustat/WRDS
    exports and standard business formats.
    Multi-year data unlocks trend charts.
    """)
with c2:
    st.markdown("""
    **💚 Step 2 — Health Score**

    A rule-based scoring engine computes
    12 financial ratios across 4 categories
    and produces a single 0–100 health score
    benchmarked against industry medians
    derived from WRDS Compustat data.
    """)
with c3:
    st.markdown("""
    **⚠️ Step 3 — Risk Detection**

    A Random Forest classifier trained on
    historical WRDS data outputs a distress
    probability. Two finance formulas —
    Altman Z-Score and Beneish M-Score —
    provide additional risk context.
    """)
with c4:
    st.markdown("""
    **🔍 Step 4 — Peer Benchmarking**

    Live competitor data is pulled from
    Yahoo Finance via yfinance. K-Means
    clustering groups companies by financial
    profile. PCA visualises the peer map
    in an interactive 2D scatter plot.
    """)

st.divider()

# ── Data & methodology ─────────────────────────────────────────────
st.subheader("🧠 Data & Methodology")

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**Training Data (Offline)**")
    st.markdown("""
    - Source: **WRDS Compustat North America Annual Fundamentals**
    - Coverage: 2009–2024, ~145,000 firm-year observations
    - Used for: training the distress model and computing industry benchmarks
    - WRDS data is used **offline only** — it never runs inside the deployed app
    - Deployment data comes exclusively from user uploads and free public sources
      (Yahoo Finance via yfinance)
    """)

with col_right:
    st.markdown("**Model Design**")
    st.markdown("""
    | Component | Type | Purpose |
    |-----------|------|---------|
    | Health Score | Rule-based | Ratio benchmarking (0–100) |
    | Random Forest | Supervised ML | Distress probability |
    | Altman Z-Score | Statistical formula | Bankruptcy indicator |
    | Beneish M-Score | Statistical formula | Earnings red-flag |
    | K-Means + PCA | Unsupervised ML | Peer grouping & visualisation |
    """)

st.divider()

# ── Distress label ─────────────────────────────────────────────────
st.subheader("🏷️ How We Define Financial Distress")
st.markdown("""
The Random Forest model uses a **forward-looking distress label**:
a firm-year is labeled distressed if the same firm reports negative net income
in the **following fiscal year**.

This design choice avoids look-ahead bias (inputs and labels come from different years),
is simple to explain to any stakeholder, and is consistent with academic distress literature.
The model was trained on firm-years up to 2017, validated on 2018–2019, and tested on
2020 and beyond — a time-based split that prevents information leakage from future data
into the training set.
""")

st.divider()

# ── Tech stack ─────────────────────────────────────────────────────
st.subheader("🛠️ Technology Stack")

t1, t2, t3 = st.columns(3)
with t1:
    st.markdown("""
    **App & Interface**
    - Python 3.11
    - Streamlit
    - Plotly (interactive charts)
    - Pandas / NumPy
    """)
with t2:
    st.markdown("""
    **Machine Learning**
    - scikit-learn
    - Random Forest Classifier
    - K-Means Clustering
    - PCA (dimensionality reduction)
    - StandardScaler
    - joblib (model serialisation)
    """)
with t3:
    st.markdown("""
    **Data Sources**
    - WRDS Compustat (offline training)
    - Yahoo Finance via yfinance (live peers)
    - User-uploaded CSV / Excel files
    - Deployment: Streamlit Cloud (free tier)
    - Version control: GitHub
    """)

st.divider()

# ── Academic references ────────────────────────────────────────────
st.subheader("📚 References")
st.markdown("""
- Altman, E.I. (1968). Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy. *Journal of Finance*, 23(4), 589–609.
- Beneish, M.D. (1999). The Detection of Earnings Manipulation. *Financial Analysts Journal*, 55(5), 24–36.
- Damodaran, A. (2024). *Damodaran Online: Data*. NYU Stern School of Business.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Compustat North America Annual Fundamentals (via WRDS). Accessed Spring 2026.
""")

st.divider()

# ── Disclaimer ─────────────────────────────────────────────────────
st.caption("""
⚠️ **Academic Disclaimer:** FinSight was built as a course project for educational purposes.
The distress model is trained on a forward-looking net income proxy, not formally verified
bankruptcy filings. Health scores are based on general financial benchmarks and may not
reflect industry-specific norms. Nothing in this app constitutes financial, investment,
or legal advice. Always consult a qualified professional before making business decisions.
""")
