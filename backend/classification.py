from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


CLASSIFICATION_NUMERIC = ["AGEP", "WKHP", "WKWN", "COMMUTE_MINUTES", "SCHL"]
CLASSIFICATION_CATEGORICAL = ["SEX_LABEL", "MAR_LABEL", "COW_LABEL", "RAC1P_LABEL", "JWTRNS_LABEL"]


def _preprocessor() -> ColumnTransformer:
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, CLASSIFICATION_NUMERIC),
            ("categorical", categorical, CLASSIFICATION_CATEGORICAL),
        ],
        sparse_threshold=0,
    )


def _classification_sample(
    data: pd.DataFrame, max_rows: int, random_state: int
) -> pd.DataFrame:
    if len(data) <= max_rows:
        return data.copy()
    sample, _ = train_test_split(
        data,
        train_size=max_rows,
        random_state=random_state,
        stratify=data["HIGH_EARNER"],
    )
    return sample.copy()


def choose_knn_k(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 3654,
) -> tuple[int, pd.DataFrame]:
    """Use five-fold cross-validation to choose k from a short course-sized grid."""
    if len(x_train) > 5_000:
        sample_index = y_train.groupby(y_train).sample(
            frac=5_000 / len(y_train), random_state=random_state
        ).index
        x_search = x_train.loc[sample_index]
        y_search = y_train.loc[sample_index]
    else:
        x_search, y_search = x_train, y_train

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    rows = []
    for k in [3, 5, 7, 11]:
        model = make_pipeline(_preprocessor(), KNeighborsClassifier(n_neighbors=k, weights="distance"))
        scores = cross_val_score(model, x_search, y_search, cv=folds, scoring="accuracy", n_jobs=-1)
        rows.append({"k": k, "mean_cv_accuracy": scores.mean(), "cv_accuracy_std": scores.std()})
    results = pd.DataFrame(rows).round(6)
    best_k = int(results.loc[results["mean_cv_accuracy"].idxmax(), "k"])
    return best_k, results


def run_classification(
    data: pd.DataFrame,
    max_rows: int = 10_000,
    random_state: int = 3654,
) -> dict[str, pd.DataFrame]:
    """Classify workers above the weighted median wage and evaluate each model."""
    sample = _classification_sample(data, max_rows=max_rows, random_state=random_state)
    feature_columns = [*CLASSIFICATION_NUMERIC, *CLASSIFICATION_CATEGORICAL]
    x = sample[feature_columns]
    y = sample["HIGH_EARNER"]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    best_k, knn_selection = choose_knn_k(x_train, y_train, random_state=random_state)
    models = {
        "Logistic regression": LogisticRegression(max_iter=2_000),
        "k-nearest neighbors": KNeighborsClassifier(n_neighbors=best_k, weights="distance"),
        "Decision tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
        "Naive Bayes": GaussianNB(),
        "Linear discriminant analysis": LinearDiscriminantAnalysis(),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    metrics = []
    confusion_rows = []
    roc_rows = []
    precision_recall_rows = []
    for name, estimator in models.items():
        model = make_pipeline(_preprocessor(), estimator)
        cv_auc = cross_val_score(model, x_train, y_train, cv=folds, scoring="roc_auc", n_jobs=-1)
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]

        metrics.append(
            {
                "model": name,
                "test_accuracy": accuracy_score(y_test, predicted),
                "precision": precision_score(y_test, predicted, zero_division=0),
                "recall": recall_score(y_test, predicted, zero_division=0),
                "f1": f1_score(y_test, predicted, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
                "average_precision": average_precision_score(y_test, probabilities),
                "mean_cv_roc_auc": cv_auc.mean(),
                "cv_roc_auc_std": cv_auc.std(),
            }
        )

        tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
        confusion_rows.append(
            {"model": name, "true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp}
        )

        false_positive_rate, true_positive_rate, thresholds = roc_curve(y_test, probabilities)
        roc_rows.extend(
            {"model": name, "false_positive_rate": fpr, "true_positive_rate": tpr, "threshold": threshold}
            for fpr, tpr, threshold in zip(false_positive_rate, true_positive_rate, thresholds)
        )
        precision, recall, thresholds = precision_recall_curve(y_test, probabilities)
        padded_thresholds = np.append(thresholds, np.nan)
        precision_recall_rows.extend(
            {"model": name, "precision": p, "recall": r, "threshold": threshold}
            for p, r, threshold in zip(precision, recall, padded_thresholds)
        )

    class_balance = (
        sample.groupby("HIGH_EARNER")
        .agg(sample_count=("PERSON_ID", "size"), weighted_population=("PWGTP", "sum"))
        .reset_index()
    )
    return {
        "metrics": pd.DataFrame(metrics).round(6),
        "confusion_matrices": pd.DataFrame(confusion_rows),
        "roc_curve": pd.DataFrame(roc_rows).round(6),
        "precision_recall_curve": pd.DataFrame(precision_recall_rows).round(6),
        "knn_selection": knn_selection,
        "class_balance": class_balance,
    }
