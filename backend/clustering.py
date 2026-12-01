from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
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
                "davies_bouldin_index": davies_bouldin_score(scaled_data, labels),
                "calinski_harabasz_index": calinski_harabasz_score(scaled_data, labels),
            }
        )
    return pd.DataFrame(rows).round(6)


def _cluster_profiles(sample: pd.DataFrame, labels, method: str) -> pd.DataFrame:
    profile_data = sample[CLUSTER_FEATURES].copy()
    profile_data["cluster"] = labels
    profiles = profile_data.groupby("cluster")[CLUSTER_FEATURES].mean().round(2)
    profiles.insert(0, "sample_count", profile_data.groupby("cluster").size())
    profiles = profiles.reset_index()
    profiles.insert(0, "method", method)
    return profiles


def run_clustering(
    data: pd.DataFrame,
    n_clusters: int | None = None,
    max_rows: int = 10_000,
    random_state: int = 3654,
) -> dict[str, pd.DataFrame]:
    """Compare hard k-means clusters with soft GMM/EM clusters."""
    sample, scaled = prepare_clustering_data(data, max_rows=max_rows, random_state=random_state)
    cluster_counts = evaluate_cluster_counts(scaled, random_state=random_state)
    if n_clusters is None:
        n_clusters = int(cluster_counts.loc[cluster_counts["silhouette_score"].idxmax(), "k"])

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    kmeans_labels = kmeans.fit_predict(scaled)

    gmm = GaussianMixture(n_components=n_clusters, n_init=3, random_state=random_state)
    gmm_labels = gmm.fit_predict(scaled)
    responsibilities = gmm.predict_proba(scaled)

    comparison = []
    for name, labels in [("k-means", kmeans_labels), ("Gaussian mixture", gmm_labels)]:
        comparison.append(
            {
                "method": name,
                "clusters": n_clusters,
                "silhouette_score": silhouette_score(
                    scaled,
                    labels,
                    sample_size=min(3_000, len(scaled)),
                    random_state=random_state,
                ),
                "davies_bouldin_index": davies_bouldin_score(scaled, labels),
                "calinski_harabasz_index": calinski_harabasz_score(scaled, labels),
            }
        )

    assignments = sample[["PERSON_ID", *CLUSTER_FEATURES]].reset_index(drop=True)
    assignments["kmeans_cluster"] = kmeans_labels
    assignments["gmm_cluster"] = gmm_labels
    assignments["gmm_confidence"] = responsibilities.max(axis=1)
    for component in range(n_clusters):
        assignments[f"gmm_probability_{component}"] = responsibilities[:, component]

    profiles = pd.concat(
        [
            _cluster_profiles(sample, kmeans_labels, "k-means"),
            _cluster_profiles(sample, gmm_labels, "Gaussian mixture"),
        ],
        ignore_index=True,
    )
    return {
        "cluster_count_metrics": cluster_counts,
        "comparison": pd.DataFrame(comparison).round(6),
        "profiles": profiles,
        "assignments": assignments.round(6),
    }
