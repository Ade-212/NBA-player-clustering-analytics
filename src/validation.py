# src/validation.py
import numpy as np
import pandas as pd
from typing import Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass

from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
from sklearn.cluster import AgglomerativeClustering, DBSCAN

# Internal metrics

def _to_array(X):
    return X.values if hasattr(X, "values") else X

def _centroids(X, labels):
    """Compute mean vector per cluster label (ignores -1)."""
    X = _to_array(X)
    uniq = [u for u in np.unique(labels) if u != -1]
    cents = {}
    for u in uniq:
        idx = np.where(labels == u)[0]
        if len(idx) > 0:
            cents[u] = X[idx].mean(axis=0)
    return cents

def separation_index(X, labels) -> float:
    """
    Simple separation index:
    mean distance to nearest centroid divided by mean in-cluster distance.
    Higher is better. Returns np.nan if not computable.
    """
    X = _to_array(X)
    uniq = [u for u in np.unique(labels) if u != -1]
    if len(uniq) < 2:
        return np.nan
    cents = _centroids(X, labels)
    # within-cluster dispersion
    within = []
    for u in uniq:
        idx = np.where(labels == u)[0]
        if len(idx) < 2:
            continue
        d = np.linalg.norm(X[idx] - cents[u], axis=1).mean()
        within.append(d)
    if not within:
        return np.nan
    mean_within = np.mean(within)
    # between-cluster (nearest centroid distances)
    cent_mat = np.stack(list(cents.values()))
    from scipy.spatial.distance import cdist
    D = cdist(cent_mat, cent_mat)
    # set diag large so it doesn't pick itself
    np.fill_diagonal(D, np.inf)
    mean_nearest_between = np.mean(np.min(D, axis=1))
    if mean_within == 0:
        return np.nan
    return float(mean_nearest_between / mean_within)

def internal_metrics(X, labels) -> Dict[str, float]:
    """
    Compute silhouette, Calinski-Harabasz, Davies-Bouldin, Separation Index.
    For DBSCAN-like labels, compute metrics on non-noise points (labels != -1).
    """
    X_ = _to_array(X)
    mask = (labels != -1)
    # need at least 2 clusters and 2 samples
    if mask.sum() < 2:
        return {"silhouette": np.nan, "calinski": np.nan, "davies": np.nan, "separation": np.nan}
    labs = labels[mask]
    if len(np.unique(labs)) < 2:
        return {"silhouette": np.nan, "calinski": np.nan, "davies": np.nan, "separation": np.nan}
    Xmask = X_[mask]
    return {
        "silhouette": silhouette_score(Xmask, labs),
        "calinski": calinski_harabasz_score(Xmask, labs),
        "davies": davies_bouldin_score(Xmask, labs),
        "separation": separation_index(Xmask, labs),
    }

# Reproducible clusterer wrappers

def cluster_gmm(X, n_components: int, covariance_type: str = "full", random_state: int = 42):
    Xs = StandardScaler().fit_transform(_to_array(X))
    model = GaussianMixture(n_components=n_components, covariance_type=covariance_type, random_state=random_state)
    return model.fit_predict(Xs)

def cluster_hier(X, n_clusters: int, linkage: str = "ward", metric: str = "euclidean"):
    Xs = StandardScaler().fit_transform(_to_array(X))
    try:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage, metric=metric)
    except TypeError:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage, affinity=metric)
    return model.fit_predict(Xs)

def cluster_dbscan(X, eps: float, min_samples: int = 6):
    Xs = StandardScaler().fit_transform(_to_array(X))
    model = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean")
    return model.fit_predict(Xs)

# CSAI via bootstrap resampling (mean pairwise ARI)

@dataclass
class StabilityResult:
    mean_ari: float
    pairwise_aris: List[float]
    details: Dict[str, object]

def bootstrap_stability(
    X,
    clusterer: Callable[..., np.ndarray],
    params: Dict[str, object],
    n_boot: int = 10,
    sample_frac: float = 0.6,
    random_state: int = 42,
    max_n: Optional[int] = None,
) -> StabilityResult:
    """
    CSAI-like stability by resampling:
    - Draw n_boot subsamples
    - Cluster each subsample with fixed params.
    - For each pair of runs, compute ARI on the intersection of indices.
    Returns mean pairwise ARI as a stability index.
    """
    rng = np.random.default_rng(random_state)
    X_arr = _to_array(X)
    n = X_arr.shape[0]

    # subsample size
    n_sub = min(int(n * sample_frac), max_n) if max_n is not None else int(n * sample_frac)
    n_sub = max(n_sub, 10)

    runs = []
    for b in range(n_boot):
        idx = rng.choice(n, size=n_sub, replace=False)
        labs = clusterer(X_arr[idx], **params)
        runs.append((idx, labs))

    aris = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            idx_i, lab_i = runs[i]
            idx_j, lab_j = runs[j]
            # intersection alignment
            inter, ai, aj = np.intersect1d(idx_i, idx_j, return_indices=True)
            if inter.size < 2:
                continue
            aris.append(adjusted_rand_score(lab_i[ai], lab_j[aj]))

    return StabilityResult(mean_ari=float(np.mean(aris)) if aris else np.nan,
                           pairwise_aris=aris,
                           details={"n_boot": n_boot, "n_sub": n_sub})

# Temporal stability (ARI between seasons for overlapping players)

@dataclass
class TemporalARIResult:
    mean_ari: float
    per_pair: pd.DataFrame  # columns: season_a, season_b, n_common, ari

def temporal_ari(
    df: pd.DataFrame,
    labels: pd.Series,
    id_col: str = "player_id",
    season_col: str = "season",
) -> TemporalARIResult:
    """
    For each adjacent season pair, compute ARI across players present in both seasons.
    Returns a table and the (weighted) mean ARI.
    """
    d = df[[id_col, season_col]].copy()
    d["label"] = labels.values
    seasons = np.sort(d[season_col].unique())
    rows = []
    for a, b in zip(seasons[:-1], seasons[1:]):
        da = d[d[season_col] == a]
        db = d[d[season_col] == b]
        merged = da.merge(db, on=id_col, suffixes=("_a", "_b"))
        n_common = len(merged)
        if n_common < 2:
            ari = np.nan
        else:
            ari = adjusted_rand_score(merged["label_a"], merged["label_b"])
        rows.append({"season_a": a, "season_b": b, "n_common": n_common, "ari": ari})
    per_pair = pd.DataFrame(rows)
    # weighted mean by n_common (ignore NaNs)
    valid = per_pair.dropna(subset=["ari"])
    wmean = np.average(valid["ari"], weights=valid["n_common"]) if not valid.empty else np.nan
    return TemporalARIResult(mean_ari=float(wmean), per_pair=per_pair)
