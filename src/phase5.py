# src/phase5.py
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering

# helpers

def to_array(X):
    return X.values if hasattr(X, "values") else X

def decade_start(season_val: int) -> int:
    return int(season_val // 10 * 10)

# fixed-K hierarchical clustering 

def hier_labels_fixed_k(X: pd.DataFrame | np.ndarray, k: int, linkage: str = "ward", metric: str = "euclidean") -> np.ndarray:
    Xs = StandardScaler().fit_transform(to_array(X))
    try:
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage, metric=metric)
    except TypeError:
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage, affinity=metric)
    return model.fit_predict(Xs)

# Phase 5.1: Annual clustering loop

def annual_hier_clustering(
    df: pd.DataFrame,
    X: pd.DataFrame,
    season_col: str = "season",
    k_year: int = 3,
    min_rows: int = 5,
    linkage: str = "ward",
    metric: str = "euclidean",
) -> pd.Series:
    """
    Returns a full-length pd.Series of labels aligned to df.index.
    For each season, run Hierarchical (fixed-K).
    """
    labels = np.full(len(df), -1, dtype=int)
    seasons = sorted(df[season_col].unique())
    for s in seasons:
        idx = df.index[df[season_col] == s]
        if len(idx) < min_rows: 
            continue
        Xi = X.loc[idx]
        labs = hier_labels_fixed_k(Xi, k=k_year, linkage=linkage, metric=metric)
        labels[idx] = labs
    return pd.Series(labels, index=df.index)

# Phase 5.2: Meta-clustering (decade mega-clusters)

@dataclass
class MegaResult:
    # mapping per (season, year_cluster_id)
    mapping: Dict[Tuple[int, int], int]
    # labels per row in df (aligned to df.index)
    row_labels: pd.Series

def _yearly_centroids(df: pd.DataFrame, X: pd.DataFrame, year_labels: pd.Series, season_col: str = "season") -> pd.DataFrame:
    """
    Build centroids per (season, year_cluster_id).
    Returns DataFrame with columns
    """
    tmp = df[[season_col]].copy()
    tmp["year_cluster"] = year_labels.values
    good = tmp["year_cluster"] != -1  # ignore noise
    tmp = tmp[good]
    Xg = X.loc[tmp.index]

    grp = tmp.groupby([season_col, "year_cluster"])
    cents = grp.apply(lambda g: Xg.loc[g.index].mean()).reset_index()
    cents.insert(2, "n", grp.size().values)  # cluster sizes
    return cents

def _meta_cluster_decade(
    centroids_df: pd.DataFrame,
    decade: int,
    k_decade: int,
    linkage: str = "ward",
    metric: str = "euclidean",
    season_col: str = "season",
) -> Dict[Tuple[int, int], int]:
    """
    Given centroids within a decade, cluster the centroids into k_decade mega-clusters.
    Returns mapping (season, year_cluster_id)
    """
    mask = (centroids_df[season_col] >= decade) & (centroids_df[season_col] <= decade + 9)
    C = centroids_df.loc[mask].copy()
    if C.empty:
        return {}

    feat_cols = [c for c in C.columns if c not in [season_col, "year_cluster", "n"]]
    labs = hier_labels_fixed_k(C[feat_cols], k=k_decade, linkage=linkage, metric=metric)
    C["mega_id"] = labs

    mapping = {(int(r[season_col]), int(r["year_cluster"])): int(r["mega_id"]) for _, r in C.iterrows()}
    return mapping

def decade_megaclusters(
    df: pd.DataFrame,
    X: pd.DataFrame,
    year_labels: pd.Series,
    k_decade: int = 6,
    season_col: str = "season",
    linkage: str = "ward",
    metric: str = "euclidean",
) -> MegaResult:
    """
    1) compute per-season cluster centroids
    2) per-decade, meta-cluster those centroids into mega-clusters (fixed-K)
    3) map back to row-level mega labels
    """
    cents = _yearly_centroids(df, X, year_labels, season_col=season_col)
    mapping_all: Dict[Tuple[int, int], int] = {}

    all_decades = sorted({decade_start(int(s)) for s in df[season_col].unique()})
    for d in all_decades:
        m = _meta_cluster_decade(cents, decade=d, k_decade=k_decade, linkage=linkage, metric=metric, season_col=season_col)
        mapping_all.update(m)

    # map back to rows
    out = np.full(len(df), -1, dtype=int)
    for i, (s, yc) in enumerate(zip(df[season_col].values, year_labels.values)):
        if yc == -1:
            continue
        key = (int(s), int(yc))
        if key in mapping_all:
            out[i] = mapping_all[key]
    return MegaResult(mapping=mapping_all, row_labels=pd.Series(out, index=df.index))

# Phase 5.3: Simple analytics for trends/inefficiency

def decade_sizes(df: pd.DataFrame, mega_labels: pd.Series, season_col: str = "season") -> pd.DataFrame:
    """Counts per mega-cluster per decade."""
    d0 = df[[season_col]].copy()
    d0["mega"] = mega_labels.values
    d0 = d0[d0["mega"] != -1]
    d0["decade"] = d0[season_col].apply(decade_start)
    return d0.groupby(["decade", "mega"]).size().reset_index(name="count")

def inefficiency_table(
    df: pd.DataFrame,
    mega_labels: pd.Series,
    minutes_col: str = "mp_per_game",
    impact_col: str = "ws_48",  # win shares per 48 minutes
    season_col: str = "season",
) -> pd.DataFrame:
    """
    A simple 'hidden gem' signal: z(impact) - z(minutes).
    Returns per mega-cluster mean stats to spot clusters with high impact / low minutes.
    """
    d = df[[season_col, minutes_col, impact_col]].copy()
    d["mega"] = mega_labels.values
    d = d[d["mega"] != -1].dropna(subset=[minutes_col, impact_col])

    # standardize columns
    for c in [minutes_col, impact_col]:
        mu, sd = d[c].mean(), d[c].std(ddof=0) or 1.0
        d[c + "_z"] = (d[c] - mu) / sd

    d["hidden_gem_score"] = d[impact_col + "_z"] - d[minutes_col + "_z"]
    return d.groupby("mega")[["hidden_gem_score", minutes_col, impact_col]].mean().reset_index()
