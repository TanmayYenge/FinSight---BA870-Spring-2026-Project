"""
models/peer_cluster.py
=======================
Groups companies by financial characteristics using K-Means clustering.

STUDENT EXPLANATION — K-MEANS CLUSTERING:

    K-Means is an UNSUPERVISED learning algorithm. Unlike Random Forest,
    it has no labeled output to learn from. Instead it finds natural
    groupings in the data.

    ALGORITHM (simplified):
        1. Randomly place K "centroids" (cluster centers) in feature space
        2. Assign each company to its nearest centroid
        3. Move each centroid to the mean of its assigned companies
        4. Repeat steps 2–3 until the assignments stop changing

    WHY USE IT FOR PEER COMPARISON?
        Financial ratios like ROA, Debt/Equity, and Asset Turnover
        naturally cluster by industry and business model.
        Companies with similar financial profiles are genuine peers —
        even across different "industries" in name.

    FEATURE SCALING:
        K-Means uses Euclidean distance. If one feature ranges 0–100
        and another ranges 0–1, the first dominates. We use
        StandardScaler to normalize everything to mean=0, std=1.

FUNCTIONS:
    cluster_peers(peer_df, user_ratios, k)   → labels, coords, cluster_profile
    get_user_cluster_label(labels, user_idx) → which cluster the user is in
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings("ignore")


# Features used for clustering (must exist in peer DataFrame)
CLUSTER_FEATURES = [
    "net_margin",
    "roa",
    "debt_to_assets",
    "asset_turnover",
    "current_ratio",
    "gross_margin",
]

# Human-readable cluster archetype names (auto-labeled based on profile)
ARCHETYPE_LABELS = [
    "Growth-Oriented",
    "Value & Stable",
    "Leveraged Operator",
    "Capital-Light Tech",
    "Distressed / Turnaround",
]


def _label_cluster(centroid: dict) -> str:
    """
    Give a plain-English name to a cluster based on its centroid values.

    STUDENT NOTE:
        This is heuristic logic — educated guesses based on financial theory.
        High ROA + High Margin → Growth/Tech
        High Debt  → Leveraged
        Negative margins → Distressed
        etc.
    """
    roa   = centroid.get("roa", 0)
    nm    = centroid.get("net_margin", 0)
    da    = centroid.get("debt_to_assets", 0.3)
    at    = centroid.get("asset_turnover", 1.0)
    gm    = centroid.get("gross_margin", 0.3)

    if nm < -0.05 or roa < -0.03:
        return "Distressed / Turnaround"
    elif da > 0.65:
        return "Leveraged Operator"
    elif gm > 0.55 and at < 0.8:
        return "Capital-Light / Tech"
    elif roa > 0.10 and nm > 0.15:
        return "High-Performance Growth"
    elif at > 1.5:
        return "Efficient Operator"
    else:
        return "Balanced / Value"


def cluster_peers(
    peer_df: pd.DataFrame,
    user_ratios: dict,
    k: int = 3,
) -> dict:
    """
    Run K-Means on a DataFrame of peer companies + the user's company.

    Args:
        peer_df     : DataFrame with peers (index=ticker, columns include CLUSTER_FEATURES)
        user_ratios : dict of the user's own computed ratios
        k           : number of clusters (default 3; good for 5–15 companies)

    Returns a dict with:
        labels          : list of cluster labels (int) for each row
        pca_coords      : list of (x, y) tuples from 2-D PCA projection
        cluster_profiles: dict of cluster_id → { feature: centroid_value, ... }
        cluster_names   : dict of cluster_id → plain-English archetype name
        user_cluster    : which cluster the user falls into (int)
        user_pca        : (x, y) PCA coordinates of the user's company
        df_with_clusters: the peer DataFrame with cluster columns added
    """

    # ── Prepare the user's company as a row ────────────────────────
    user_row = {feat: user_ratios.get(feat, np.nan) for feat in CLUSTER_FEATURES}
    user_series = pd.Series(user_row, name="YOUR_COMPANY")

    # ── Combine user + peers ───────────────────────────────────────
    combined = peer_df[CLUSTER_FEATURES].copy()
    combined.loc["YOUR_COMPANY"] = user_series
    combined = combined.fillna(combined.median())  # impute missing with median

    # ── Scale features ─────────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(combined)

    # ── K-Means ────────────────────────────────────────────────────
    # n_init=10: run K-Means 10 times with different seeds, pick best
    n_clusters = min(k, len(combined))   # can't have more clusters than points
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    # ── PCA for 2-D visualization ──────────────────────────────────
    # PCA (Principal Component Analysis) compresses N dimensions → 2
    # for plotting. It finds the two axes that capture the most variance.
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    # ── Cluster profiles (unscaled centroids) ─────────────────────
    combined["_cluster"] = labels
    combined["_pca_x"]   = X_pca[:, 0]
    combined["_pca_y"]   = X_pca[:, 1]

    cluster_profiles = {}
    cluster_names    = {}
    for cluster_id in range(n_clusters):
        mask = combined["_cluster"] == cluster_id
        centroid = combined.loc[mask, CLUSTER_FEATURES].mean().to_dict()
        cluster_profiles[cluster_id] = {k: round(v, 4) for k, v in centroid.items()}
        cluster_names[cluster_id] = _label_cluster(centroid)

    # User's cluster and position
    user_idx     = list(combined.index).index("YOUR_COMPANY")
    user_cluster = int(labels[user_idx])
    user_pca     = (float(X_pca[user_idx, 0]), float(X_pca[user_idx, 1]))

    # Clean up helper cols for return
    df_out = combined.copy()

    return {
        "labels":           labels.tolist(),
        "pca_coords":       X_pca.tolist(),
        "cluster_profiles": cluster_profiles,
        "cluster_names":    cluster_names,
        "user_cluster":     user_cluster,
        "user_pca":         user_pca,
        "df_with_clusters": df_out,
        "pca_variance":     pca.explained_variance_ratio_.tolist(),
    }


def explain_variance(pca_variance: list) -> str:
    """Generate a plain-English explanation of how much PCA captured."""
    total = round(sum(pca_variance[:2]) * 100, 1)
    return (
        f"The 2-D chart captures **{total}%** of the total variation across "
        f"all {len(CLUSTER_FEATURES)} financial metrics. "
        f"Companies plotted near each other have similar financial profiles."
    )
