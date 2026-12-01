from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from .classification import run_classification
from .clustering import run_clustering
from .data import (
    DEFAULT_INPUT,
    clean_person_data,
    load_source,
    validate_input_file,
    weighted_median,
)
from .modeling import (
    calculate_vif,
    compare_outlier_sensitivity,
    flag_outliers,
    run_pca_svd,
    run_regression,
)
from .statistics import (
    correlation_tables,
    covariance_and_correlation,
    distance_metrics,
    hypothesis_tests,
    normality_results,
)


@lru_cache(maxsize=2)
def load_dashboard_data(input_path: str | Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Load and clean the source once for reuse by Dash callbacks."""
    metadata = validate_input_file(Path(input_path))
    cleaned, _ = clean_person_data(load_source(metadata))
    return cleaned


def filter_workers(
    data: pd.DataFrame,
    age_range: tuple[int, int] | list[int] | None = None,
    education_levels: list[str] | None = None,
    worker_classes: list[str] | None = None,
    commute_modes: list[str] | None = None,
    sexes: list[str] | None = None,
) -> pd.DataFrame:
    """Apply common dashboard filters without changing the shared data frame."""
    filtered = data
    if age_range is not None:
        lower, upper = age_range
        filtered = filtered.loc[filtered["AGEP"].between(lower, upper)]
    if education_levels:
        filtered = filtered.loc[
            filtered["EDUCATION_LEVEL"].astype("string").isin(education_levels)
        ]
    if worker_classes:
        filtered = filtered.loc[filtered["COW_LABEL"].isin(worker_classes)]
    if commute_modes:
        filtered = filtered.loc[filtered["JWTRNS_LABEL"].isin(commute_modes)]
    if sexes:
        filtered = filtered.loc[filtered["SEX_LABEL"].isin(sexes)]
    return filtered.copy()


def weighted_wage_summary(data: pd.DataFrame) -> dict[str, float | int]:
    """Return callback-ready wage metrics for the current dashboard slice."""
    if data.empty:
        return {
            "sample_count": 0,
            "weighted_population": 0,
            "mean_wage": 0.0,
            "median_wage": 0.0,
        }
    weights = data["PWGTP"]
    return {
        "sample_count": int(len(data)),
        "weighted_population": int(weights.sum()),
        "mean_wage": float((data["WAGP"] * weights).sum() / weights.sum()),
        "median_wage": weighted_median(data["WAGP"], weights),
    }


def statistical_analysis(data: pd.DataFrame, random_state: int = 3654) -> dict:
    covariance, _ = covariance_and_correlation(data)
    normality, qq_points = normality_results(data, random_state=random_state)
    return {
        "covariance": covariance,
        **correlation_tables(data),
        "distances": distance_metrics(data),
        "normality": normality,
        "qq_points": qq_points,
        "hypothesis_tests": hypothesis_tests(data),
    }


def outlier_analysis(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return flag_outliers(data)


def regression_analysis(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return run_regression(data)


def regression_sensitivity(data: pd.DataFrame) -> pd.DataFrame:
    return compare_outlier_sensitivity(data)


def vif_analysis(data: pd.DataFrame) -> pd.DataFrame:
    return calculate_vif(data)


def pca_svd_analysis(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return run_pca_svd(data)


def classification_analysis(
    data: pd.DataFrame, max_rows: int = 10_000
) -> dict[str, pd.DataFrame]:
    return run_classification(data, max_rows=max_rows)


def clustering_analysis(
    data: pd.DataFrame,
    n_clusters: int | None = None,
    max_rows: int = 10_000,
) -> dict[str, pd.DataFrame]:
    return run_clustering(data, n_clusters=n_clusters, max_rows=max_rows)
