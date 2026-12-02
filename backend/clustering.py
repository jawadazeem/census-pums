from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


CLUSTER_FEATURES = ["AGEP", "WAGP", "WKHP", "WKWN", "COMMUTE_MINUTES", "SCHL"]


def prepare_clustering_data(
    data: pd.DataFrame, max_rows: int = 10_000, random_state: int = 3654
) -> tuple[pd.DataFrame, object]:
    """Take a reproducible sample and standardize the clustering features."""
    sample = data.sample(min(max_rows, len(data)), random_state=random_state).copy()
    matrix = SimpleImputer(strategy="median").fit_transform(sample[CLUSTER_FEATURES])
    scaled = StandardScaler().fit_transform(matrix)
    return sample, scaled


def evaluate_cluster_counts(
    scaled_data,
    k_values=range(2, 7),
    random_state: int = 3654,
) -> pd.DataFrame:
    """Return elbow and cluster-quality measures for choosing k."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = model.fit_predict(scaled_data)
        rows.append(
            {
                "k": k,
                "within_cluster_sum_of_squares": model.inertia_,
                "silhouette_score": silhouette_score(
                    scaled_data,
                    labels,
                    sample_size=min(3_000, len(scaled_data)),
                    random_state=random_state,
                ),
            }
        )
    return pd.DataFrame(rows).round(6)


def _cluster_profiles(sample: pd.DataFrame, labels) -> pd.DataFrame:
    profile_data = sample[CLUSTER_FEATURES].copy()
    profile_data["cluster"] = labels
    profiles = profile_data.groupby("cluster")[CLUSTER_FEATURES].mean().round(2)
    profiles.insert(0, "sample_count", profile_data.groupby("cluster").size())
    return profiles.reset_index()


def run_clustering(
    data: pd.DataFrame,
    n_clusters: int | None = None,
    max_rows: int = 10_000,
    random_state: int = 3654,
) -> dict[str, pd.DataFrame]:
    """Run k-means after choosing k with the highest silhouette score."""
    sample, scaled = prepare_clustering_data(data, max_rows=max_rows, random_state=random_state)
    cluster_counts = evaluate_cluster_counts(scaled, random_state=random_state)
    if n_clusters is None:
        n_clusters = int(cluster_counts.loc[cluster_counts["silhouette_score"].idxmax(), "k"])
    elif n_clusters not in cluster_counts["k"].to_numpy():
        raise ValueError("n_clusters must be between 2 and 6")

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    kmeans_labels = kmeans.fit_predict(scaled)
    selected = cluster_counts.loc[cluster_counts["k"].eq(n_clusters)].copy()
    selected.insert(0, "method", "k-means")

    assignments = sample[["PERSON_ID", *CLUSTER_FEATURES]].reset_index(drop=True)
    assignments["kmeans_cluster"] = kmeans_labels
    return {
        "cluster_count_metrics": cluster_counts,
        "selected_model": selected.reset_index(drop=True),
        "profiles": _cluster_profiles(sample, kmeans_labels),
        "assignments": assignments.round(6),
    }
