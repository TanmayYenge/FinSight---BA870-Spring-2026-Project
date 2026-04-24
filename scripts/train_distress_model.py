"""
scripts/train_distress_model.py
================================
OFFLINE SCRIPT — Run this ONCE on your WRDS/Compustat data.
This is NOT part of the Streamlit app.

OUTPUT (saved to assets/):
    rf_pipeline.pkl     — trained sklearn Pipeline (StandardScaler + RF)
    rf_features.json    — exact feature list in training order
    model_metrics.json  — ROC-AUC, split info, feature importance

HOW TO RUN:
    python scripts/train_distress_model.py --input data/compustat_annual.csv

WRDS REQUIRED VARIABLES:
    gvkey, fyear, sic,
    at, sale, ni, act, lct, lt,
    dltt, dlc,          ← both short AND long-term debt
    invt, che, rect,
    xint, oiadp,
    ceq, seq,           ← ceq preferred, seq as fallback
    cogs

DISTRESS LABEL:
    A firm-year is labeled DISTRESSED (1) if in the NEXT fiscal year
    net income < 0.  This is a forward-looking proxy that avoids
    look-ahead bias and is simple enough to defend in class.

TIME-BASED SPLIT:
    Train      : fyear ≤ 2017   (~70% of data)
    Validation : 2018–2019      (~15%)
    Test       : fyear ≥ 2020   (~15%)
    Financial data is time-ordered; a time split prevents leakage from
    future years into the training set.

DEBT DEFINITION:
    total_debt = dltt + dlc  (long-term debt + current portion of LTD)
    This matches how the Streamlit app presents leverage to users and
    how build_benchmarks.py defines it.

EQUITY DEFINITION:
    Prefer ceq (common equity); fall back to seq (total stockholders'
    equity) when ceq is missing.  seq is always >= ceq and includes
    preferred equity, but it is far less frequently null in Compustat.
"""

import pandas as pd
import numpy as np
import joblib
import json
import argparse
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

# ── Output paths ───────────────────────────────────────────────────
ASSETS_DIR      = Path(__file__).parent.parent / "assets"
OUT_PIPELINE    = ASSETS_DIR / "rf_pipeline.pkl"
OUT_FEATURES    = ASSETS_DIR / "rf_features.json"
OUT_METRICS     = ASSETS_DIR / "model_metrics.json"

# ── Feature list ───────────────────────────────────────────────────
# Must stay in sync with risk_model.py and data_loader.py ratio names.
FEATURES = [
    "current_ratio",
    "quick_ratio",
    "gross_margin",
    "net_margin",
    "roa",
    "roe",
    "debt_to_equity",
    "debt_to_assets",
    "asset_turnover",
    "interest_coverage",
]


def _col(df: pd.DataFrame, *names) -> pd.Series:
    """Return the first column found among aliases, or NaN series."""
    for n in names:
        if n in df.columns:
            return df[n].astype(float)
    return pd.Series(np.nan, index=df.index)


def build_ratio_panel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute financial ratios from raw Compustat annual fundamentals.

    KEY DESIGN DECISIONS vs prior version:
      - total_debt  = dltt + dlc  (both components, not just long-term)
      - equity      = ceq, with seq as fallback when ceq is null
        (seq is more frequently populated in Compustat)
      - gross_profit is derived from sale - cogs because Compustat
        does not always have a separate gp field
    """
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

    # ── Total debt: short-term + long-term ─────────────────────────
    dltt = _col(df, "dltt")
    dlc  = _col(df, "dlc")
    total_debt = dltt.fillna(0) + dlc.fillna(0)
    # If both columns were missing, treat as NaN not 0
    both_missing = dltt.isna() & dlc.isna()
    total_debt[both_missing] = np.nan

    # ── Equity: ceq preferred, seq as fallback ─────────────────────
    ceq = _col(df, "ceq")
    seq = _col(df, "seq")
    equity = ceq.where(ceq.notna(), seq)   # use seq only where ceq is null

    # ── Gross profit ───────────────────────────────────────────────
    gp = sale - cogs

    panel = pd.DataFrame(index=df.index)

    # Carry identifiers for labelling and splitting
    for c in ["gvkey", "fyear", "sic"]:
        if c in df.columns:
            panel[c] = df[c]

    # Raw net income needed to build the distress label
    panel["_ni"] = ni

    # Ratios — replace zero denominators with NaN (not divide-by-zero)
    panel["current_ratio"]     = act  / lct.replace(0, np.nan)
    panel["quick_ratio"]       = (act - invt.fillna(0)) / lct.replace(0, np.nan)
    panel["gross_margin"]      = gp   / sale.replace(0, np.nan)
    panel["net_margin"]        = ni   / sale.replace(0, np.nan)
    panel["roa"]               = ni   / ta.replace(0, np.nan)
    panel["roe"]               = ni   / equity.replace(0, np.nan)
    panel["debt_to_equity"]    = total_debt / equity.replace(0, np.nan)
    panel["debt_to_assets"]    = lt   / ta.replace(0, np.nan)
    panel["asset_turnover"]    = sale / ta.replace(0, np.nan)
    panel["interest_coverage"] = oi   / xint.replace(0, np.nan)

    # Clip extreme outliers (1st–99th percentile) to reduce noise
    for feat in FEATURES:
        if feat in panel.columns:
            lo = panel[feat].quantile(0.01)
            hi = panel[feat].quantile(0.99)
            panel[feat] = panel[feat].clip(lo, hi)

    return panel


def build_distress_labels(panel: pd.DataFrame) -> pd.Series:
    """
    Forward-looking distress label.

    Label = 1 if the SAME firm's net income is negative in the
    NEXT fiscal year.  We require gvkey + fyear to link consecutive
    observations.  The last observation per firm has no "next year"
    and is dropped (set to NaN).

    Fallback (no gvkey/fyear): same-year proxy using net_margin < 0
    combined with high leverage.  Clearly less rigorous but keeps
    the script runnable on non-standard inputs.
    """
    if "gvkey" in panel.columns and "fyear" in panel.columns:
        panel = panel.sort_values(["gvkey", "fyear"])
        panel["_ni_next"] = panel.groupby("gvkey")["_ni"].shift(-1)
        label = (panel["_ni_next"] < 0).astype(float)
        # Mark last obs per firm as invalid (no next year available)
        is_last = panel.groupby("gvkey")["fyear"].transform("max") == panel["fyear"]
        label[is_last] = np.nan
        return label

    print("⚠️  No gvkey/fyear identifiers — using same-year proxy label.")
    return (
        (panel["net_margin"] < 0) |
        ((panel["debt_to_assets"] > 0.7) & (panel["current_ratio"] < 0.8))
    ).astype(int)


def train_and_save(input_path: str) -> None:
    print("=" * 65)
    print("  FinSight — Offline Distress Model Training")
    print("  Source: WRDS Compustat Annual Fundamentals")
    print("=" * 65)

    # 1. Load ──────────────────────────────────────────────────────
    print(f"\n[1/5] Loading: {input_path}")
    df = pd.read_csv(input_path, low_memory=False)
    print(f"      {len(df):,} rows × {len(df.columns)} columns")

    # 2. Build ratio panel ─────────────────────────────────────────
    print("\n[2/5] Computing financial ratios...")
    panel = build_ratio_panel(df)

    # Keep only rows where ALL training features are present
    complete = panel[FEATURES].notna().all(axis=1)
    panel    = panel[complete].copy()
    print(f"      {len(panel):,} firm-years with complete ratio data")

    # 3. Build labels ──────────────────────────────────────────────
    print("\n[3/5] Building next-year distress labels...")
    labels = build_distress_labels(panel).reindex(panel.index)

    valid  = labels.notna()
    panel  = panel[valid]
    labels = labels[valid].astype(int)

    n_dist = int(labels.sum())
    print(f"      Distressed: {n_dist:,} ({n_dist/len(labels):.1%})  |  "
          f"Healthy: {len(labels)-n_dist:,}  |  Total: {len(labels):,}")

    # 4. Time-based split ──────────────────────────────────────────
    print("\n[4/5] Time-based train / validation / test split...")

    if "fyear" in panel.columns:
        yr       = panel["fyear"].astype(int)
        tr_mask  = yr <= 2017
        val_mask = (yr >= 2018) & (yr <= 2019)
        te_mask  = yr >= 2020
    else:
        n = len(panel)
        idx      = panel.index
        tr_mask  = pd.Series(False, index=idx)
        val_mask = pd.Series(False, index=idx)
        te_mask  = pd.Series(False, index=idx)
        tr_mask.iloc[:int(n*0.70)]              = True
        val_mask.iloc[int(n*0.70):int(n*0.85)] = True
        te_mask.iloc[int(n*0.85):]              = True

    X_train = panel.loc[tr_mask,  FEATURES]
    y_train = labels[tr_mask]
    X_val   = panel.loc[val_mask, FEATURES]
    y_val   = labels[val_mask]
    X_test  = panel.loc[te_mask,  FEATURES]
    y_test  = labels[te_mask]

    print(f"      Train  (≤2017):      {len(X_train):>6,}  "
          f"({y_train.mean():.1%} distressed)")
    print(f"      Val    (2018-19):    {len(X_val):>6,}  "
          f"({y_val.mean():.1%} distressed)")
    print(f"      Test   (≥2020):      {len(X_test):>6,}  "
          f"({y_test.mean():.1%} distressed)")

    # 5. Train ─────────────────────────────────────────────────────
    print("\n[5/5] Training Random Forest pipeline...")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",   # compensates for class imbalance
            random_state=42,
            n_jobs=-1,
        )),
    ])
    pipeline.fit(X_train, y_train)

    # Evaluate ─────────────────────────────────────────────────────
    metrics_out = {
        "source":        "WRDS Compustat Annual Fundamentals",
        "label":         "Next-year net income < 0 (forward-looking distress proxy)",
        "time_split":    {
            "train":     "fyear ≤ 2017",
            "val":       "2018–2019",
            "test":      "fyear ≥ 2020",
        },
        "training_rows": int(len(X_train)),
        "distress_rate": float(labels.mean()),
        "features":      FEATURES,
        "debt_definition":   "dltt + dlc (long-term + current portion)",
        "equity_definition": "ceq preferred; seq as fallback",
    }

    print("\n📊 Model Performance:")
    for split_name, X_ev, y_ev in [
        ("Validation (2018-19)", X_val,  y_val),
        ("Test       (≥2020)",   X_test, y_test),
    ]:
        if len(X_ev) == 0:
            continue
        y_pred = pipeline.predict(X_ev)
        y_prob = pipeline.predict_proba(X_ev)[:, 1]
        auc    = roc_auc_score(y_ev, y_prob)
        print(f"\n  {split_name}  (n={len(X_ev):,})  ROC-AUC = {auc:.4f}")
        print(classification_report(
            y_ev, y_pred,
            target_names=["Healthy", "Distressed"],
            zero_division=0,
        ))
        key = "test_auc" if "Test" in split_name else "validation_auc"
        metrics_out[key] = round(auc, 4)

    # Feature importance
    rf_model = pipeline.named_steps["rf"]
    feat_imp = {
        f: round(float(v * 100), 1)
        for f, v in zip(FEATURES, rf_model.feature_importances_)
    }
    metrics_out["feature_importance"] = feat_imp

    print("\n📈 Feature Importance:")
    for f, imp in sorted(feat_imp.items(), key=lambda x: -x[1]):
        bar = "█" * int(imp / 2)
        print(f"  {f:26s} {bar} {imp:.1f}%")

    # Save ─────────────────────────────────────────────────────────
    ASSETS_DIR.mkdir(exist_ok=True)

    joblib.dump(pipeline, OUT_PIPELINE)
    with open(OUT_FEATURES, "w") as fh:
        json.dump({"features": FEATURES, "version": "1.0"}, fh, indent=2)
    with open(OUT_METRICS, "w") as fh:
        json.dump(metrics_out, fh, indent=2)

    size_kb = OUT_PIPELINE.stat().st_size // 1024
    print(f"\n✅ Saved to assets/:")
    print(f"   rf_pipeline.pkl     ({size_kb} KB)")
    print(f"   rf_features.json")
    print(f"   model_metrics.json")
    print("\n🚀 Now run:  streamlit run app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train FinSight distress model on WRDS Compustat data"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to Compustat Annual CSV (e.g. data/compustat_annual.csv)",
    )
    args = parser.parse_args()
    train_and_save(args.input)
