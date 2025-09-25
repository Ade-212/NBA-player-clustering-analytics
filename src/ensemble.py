# src/ensemble.py
import numpy as np
from typing import List, Optional
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score


def coassociation_matrix(labelings: List[np.ndarray]) -> np.ndarray:
    """
    Build's a co-association matrix: fraction of methods that place each pair in the same cluster.
    Ignores comparisons where either sample is labeled -1 (noise).
    """
    L = [np.asarray(l) for l in labelings]
    n = L[0].shape[0]
    M = np.zeros((n, n), dtype=float)
    C = np.zeros((n, n), dtype=float)  # counts of valid comparisons

    for lab in L:
        valid = lab != -1
        for c in np.unique(lab[valid]):
            idx = np.where(lab == c)[0]
            M[np.ix_(idx, idx)] += 1.0
        # add to counts only where both are valid points
        vv = np.outer(valid, valid).astype(float)
        C += vv

    with np.errstate(divide="ignore", invalid="ignore"):
        co = np.divide(M, C, out=np.zeros_like(M), where=C > 0)
    np.fill_diagonal(co, 1.0)
    return co


def consensus_from_coassoc(co: np.ndarray, n_clusters: int, linkage: str = "average") -> np.ndarray:
    """Cluster 1 - coassoc with Agglomerative to get consensus labels."""
    dist = 1.0 - co
    try:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage, metric="precomputed")
    except TypeError:
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage, affinity="precomputed")
    labels = model.fit_predict(dist)
    return labels


def mean_ari(labelings: List[np.ndarray]) -> float:
    """Average pairwise Adjusted Rand Index across labelings."""
    m, s = 0, 0.0
    for i in range(len(labelings)):
        for j in range(i + 1, len(labelings)):
            s += adjusted_rand_score(labelings[i], labelings[j])
            m += 1
    return s / m if m else np.nan
