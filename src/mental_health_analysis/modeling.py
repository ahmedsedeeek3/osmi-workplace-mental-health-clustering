from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import OneHotEncoder

from .config import RANDOM_SEED


def encode_features(data: pd.DataFrame) -> tuple[np.ndarray, OneHotEncoder]:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float64,
    )
    encoded = encoder.fit_transform(data.astype(str))
    return encoded, encoder


def reduce_features(encoded: np.ndarray) -> tuple[np.ndarray, PCA]:
    pca = PCA(n_components=0.90, svd_solver="full", random_state=RANDOM_SEED)
    reduced = pca.fit_transform(encoded)
    return reduced, pca


def _scores(features: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    counts = np.bincount(labels)
    return {
        "silhouette": float(silhouette_score(features, labels)),
        "davies_bouldin": float(davies_bouldin_score(features, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(features, labels)),
        "minimum_cluster_share": float(counts.min() / counts.sum()),
    }


def evaluate_candidates(
    features: np.ndarray, k_values: Iterable[int] = range(2, 9)
) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    for k in k_values:
        kmeans = KMeans(
            n_clusters=k,
            n_init=50,
            random_state=RANDOM_SEED,
            algorithm="lloyd",
        )
        labels = kmeans.fit_predict(features)
        records.append(
            {
                "algorithm": "k-means",
                "k": k,
                **_scores(features, labels),
                "inertia": float(kmeans.inertia_),
                "bic": np.nan,
            }
        )

        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            n_init=10,
            reg_covar=1e-5,
            random_state=RANDOM_SEED,
        )
        labels = gmm.fit_predict(features)
        records.append(
            {
                "algorithm": "GMM",
                "k": k,
                **_scores(features, labels),
                "inertia": np.nan,
                "bic": float(gmm.bic(features)),
            }
        )

        hierarchical = AgglomerativeClustering(n_clusters=k, linkage="ward")
        labels = hierarchical.fit_predict(features)
        records.append(
            {
                "algorithm": "hierarchical",
                "k": k,
                **_scores(features, labels),
                "inertia": np.nan,
                "bic": np.nan,
            }
        )
    return pd.DataFrame.from_records(records)


def choose_kmeans_k(metrics: pd.DataFrame) -> int:
    candidates = metrics.loc[
        metrics["algorithm"].eq("k-means")
        & metrics["minimum_cluster_share"].ge(0.08)
    ].copy()
    if candidates.empty:
        raise ValueError("No balanced k-means candidate was found")
    # Silhouette is the primary internal validation criterion. The balance
    # constraint prevents selecting a tiny group that is not actionable for HR.
    return int(candidates.sort_values("silhouette", ascending=False).iloc[0]["k"])


def fit_final_model(
    features: np.ndarray, k: int
) -> tuple[KMeans, np.ndarray]:
    model = KMeans(
        n_clusters=k,
        n_init=100,
        random_state=RANDOM_SEED,
        algorithm="lloyd",
    )
    labels = model.fit_predict(features)
    return model, labels


def seed_stability(features: np.ndarray, k: int, seeds: Iterable[int] = range(10)) -> float:
    reference = KMeans(
        n_clusters=k, n_init=50, random_state=RANDOM_SEED
    ).fit_predict(features)
    scores = []
    for seed in seeds:
        labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(features)
        scores.append(adjusted_rand_score(reference, labels))
    return float(np.mean(scores))

