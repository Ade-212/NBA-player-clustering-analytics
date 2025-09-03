# src/clustering.py
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from sklearn.mixture import GaussianMixture
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors


@dataclass
class ClusteringResult:
    labels: np.ndarray
    model: object
    metrics: Dict[str, float]
    params: Dict[str, object]


def _to_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    return X.values if isinstance(X, pd.DataFrame) else X


def evaluate_clustering(X: pd.DataFrame | np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    X_ = _to_array(X)
    uniq = np.unique(labels)
    valid = (len(uniq) >= 2) and (np.sum(labels == uniq[0]) != len(labels))  # not a single cluster
    if not valid or np.all(labels == -1):
        return {"silhouette": np.nan, "calinski": np.nan, "davies": np.nan}
    return {
        "silhouette": silhouette_score(X_, labels, metric="euclidean"),
        "calinski": calinski_harabasz_score(X_, labels),
        "davies": davies_bouldin_score(X_, labels),
    }


# ---------- Gaussian Mixture ----------
def fit_gmm(
    X: pd.DataFrame | np.ndarray,
    n_components_list: List[int],
    covariance_type: str = "full",
    random_state: int = 42,
    scale: bool = True,
) -> Dict[int, ClusteringResult]:
    X_ = _to_array(X)
    if scale:
        X_ = StandardScaler().fit_transform(X_)
    out: Dict[int, ClusteringResult] = {}
    for k in n_components_list:
        gm = GaussianMixture(n_components=k, covariance_type=covariance_type, random_state=random_state)
        labels = gm.fit_predict(X_)
        out[k] = ClusteringResult(labels, gm, evaluate_clustering(X_, labels), {"n_components": k})
    return out


# ---------- Hierarchical (Ward / others) ----------
def fit_hierarchical(
    X: pd.DataFrame | np.ndarray,
    n_clusters_list: List[int],
    linkage: str = "ward",
    metric: str = "euclidean",
    scale: bool = True,
) -> Dict[int, ClusteringResult]:
    X_ = _to_array(X)
    if scale:
        X_ = StandardScaler().fit_transform(X_)
    out: Dict[int, ClusteringResult] = {}
    for k in n_clusters_list:
        # sklearn >=1.2: metric param, else affinity
        try:
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage, metric=metric)
        except TypeError:
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage, affinity=metric)
        labels = model.fit_predict(X_)
        out[k] = ClusteringResult(labels, model, evaluate_clustering(X_, labels), {"n_clusters": k, "linkage": linkage})
    return out


# ---------- DBSCAN (ε sweep) ----------
def kdist_eps_grid(
    X: pd.DataFrame | np.ndarray, min_samples: int = 5, quantiles: Tuple[float, float] = (0.10, 0.90), steps: int = 12
) -> List[float]:
    """Heuristic grid for eps using k-distance curve (k=min_samples)."""
    X_ = _to_array(X)
    X_ = StandardScaler().fit_transform(X_)  # DBSCAN is scale-sensitive
    nn = NearestNeighbors(n_neighbors=min_samples)
    nn.fit(X_)
    dists, _ = nn.kneighbors(X_)
    kdist = np.sort(dists[:, -1])
    lo, hi = np.quantile(kdist, quantiles)
    return np.linspace(lo, hi, steps).tolist()


def fit_dbscan_sweep(
    X: pd.DataFrame | np.ndarray,
    eps_list: Optional[List[float]] = None,
    min_samples: int = 5,
    scale_before: bool = True,
) -> Dict[float, ClusteringResult]:
    X_ = _to_array(X)
    if scale_before:
        scaler = StandardScaler().fit(X_)
        Xs = scaler.transform(X_)
    else:
        Xs = X_
    if eps_list is None:
        eps_list = kdist_eps_grid(X, min_samples=min_samples)
    out: Dict[float, ClusteringResult] = {}
    for eps in eps_list:
        model = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean")
        labels = model.fit_predict(Xs)
        out[round(eps, 6)] = ClusteringResult(labels, model, evaluate_clustering(Xs, labels), {"eps": eps, "min_samples": min_samples})
    return out


def pick_best(result_dict: Dict, metric: str = "silhouette"):
    """Return key and result with the highest metric (ignoring NaN)."""
    best_key, best_val = None, -np.inf
    for k, res in result_dict.items():
        val = res.metrics.get(metric, np.nan)
        if np.isnan(val):
            continue
        if val > best_val:
            best_key, best_val = k, val
    return best_key, result_dict.get(best_key)
