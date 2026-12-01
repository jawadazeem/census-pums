from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


REGRESSION_NUMERIC = ["AGEP", "WKHP", "WKWN", "COMMUTE_MINUTES", "SCHL"]
REGRESSION_CATEGORICAL = [
    "SEX_LABEL",
    "MAR_LABEL",
    "COW_LABEL",
    "RAC1P_LABEL",
    "JWTRNS_LABEL",
]
PCA_FEATURES = ["AGEP", "WAGP", "WKHP", "WKWN", "COMMUTE_MINUTES", "SCHL"]


def flag_outliers(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Flag IQR outliers without deleting valid records from the main data."""
    flagged = data.copy()
    rules = []
    for column in ["WAGP", "WKHP"]:
        q1, q3 = flagged[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        flag_column = f"{column}_OUTLIER"
        flagged[flag_column] = flagged[column].lt(lower) | flagged[column].gt(upper)
        rules.append(
            {
                "variable": column,
                "lower_bound": lower,
                "upper_bound": upper,
                "flagged_rows": int(flagged[flag_column].sum()),
                "action": (
                    "Exclude only for sensitivity analysis"
                    if column == "WAGP"
                    else "Retain valid ACS values from 1 to 99"
                ),
            }
        )

    sensitivity = flagged.loc[~flagged["WAGP_OUTLIER"]].copy()
    return {
        "data": flagged,
        "rules": pd.DataFrame(rules).round(2),
        "wage_sensitivity_data": sensitivity,
    }


def prepare_regression_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    columns = [*REGRESSION_NUMERIC, *REGRESSION_CATEGORICAL, "WAGP"]
    frame = data[columns].copy()
    for column in REGRESSION_NUMERIC:
        frame[column] = frame[column].fillna(frame[column].median())
    for column in REGRESSION_CATEGORICAL:
        frame[column] = frame[column].astype("string").fillna("Missing or unknown")

    predictors = pd.get_dummies(
        frame[[*REGRESSION_NUMERIC, *REGRESSION_CATEGORICAL]],
        columns=REGRESSION_CATEGORICAL,
        drop_first=True,
        dtype=float,
    )
    return predictors, np.log1p(frame["WAGP"])


def run_regression(data: pd.DataFrame, random_state: int = 3654) -> dict[str, pd.DataFrame]:
    """Compare the Lecture 11 linear and regularized regression models."""
    x, y = prepare_regression_data(data)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=random_state
    )
    models = {
        "OLS": LinearRegression(),
        "Ridge": make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-3, 3, 25), cv=5),
        ),
        "Lasso": make_pipeline(
            StandardScaler(),
            LassoCV(cv=5, random_state=random_state, max_iter=10_000, n_jobs=-1),
        ),
        "Elastic net": make_pipeline(
            StandardScaler(),
            ElasticNetCV(
                l1_ratio=[0.1, 0.5, 0.9],
                cv=5,
                random_state=random_state,
                max_iter=10_000,
                n_jobs=-1,
            ),
        ),
    }

    metric_rows = []
    coefficient_rows = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        predicted_log_wage = model.predict(x_test)
        predicted_wage = np.expm1(predicted_log_wage).clip(min=0)
        actual_wage = np.expm1(y_test)
        fitted_model = model[-1] if hasattr(model, "steps") else model
        metric_rows.append(
            {
                "model": name,
                "log_rmse": np.sqrt(mean_squared_error(y_test, predicted_log_wage)),
                "log_mae": mean_absolute_error(y_test, predicted_log_wage),
                "test_r_squared": r2_score(y_test, predicted_log_wage),
                "wage_mae_dollars": mean_absolute_error(actual_wage, predicted_wage),
                "alpha": getattr(fitted_model, "alpha_", np.nan),
                "l1_ratio": getattr(fitted_model, "l1_ratio_", np.nan),
            }
        )
        coefficient_rows.extend(
            {
                "model": name,
                "feature": feature,
                "coefficient": coefficient,
                "scale": "original" if name == "OLS" else "standardized",
            }
            for feature, coefficient in zip(x.columns, fitted_model.coef_)
        )
        coefficient_rows.append(
            {
                "model": name,
                "feature": "Intercept",
                "coefficient": fitted_model.intercept_,
                "scale": "original" if name == "OLS" else "standardized",
            }
        )

    inference = sm.OLS(y_train, sm.add_constant(x_train)).fit()
    overall_test = pd.DataFrame(
        [
            {
                "null_hypothesis": "All regression slopes equal zero",
                "f_statistic": inference.fvalue,
                "p_value": inference.f_pvalue,
                "r_squared": inference.rsquared,
                "adjusted_r_squared": inference.rsquared_adj,
                "conclusion": (
                    "At least one predictor is associated with log wage"
                    if inference.f_pvalue < 0.05
                    else "No evidence that the predictors are associated with log wage"
                ),
            }
        ]
    )
    return {
        "metrics": pd.DataFrame(metric_rows).round(6),
        "coefficients": pd.DataFrame(coefficient_rows).round(6),
        "overall_f_test": overall_test.round(6),
    }


def compare_outlier_sensitivity(
    data: pd.DataFrame, random_state: int = 3654
) -> pd.DataFrame:
    flagged = flag_outliers(data)
    datasets = {
        "All valid wages": data,
        "Without IQR wage outliers": flagged["wage_sensitivity_data"],
    }
    rows = []
    for label, frame in datasets.items():
        x, y = prepare_regression_data(frame)
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=random_state
        )
        predicted = LinearRegression().fit(x_train, y_train).predict(x_test)
        rows.append(
            {
                "dataset": label,
                "rows": len(frame),
                "log_rmse": np.sqrt(mean_squared_error(y_test, predicted)),
                "test_r_squared": r2_score(y_test, predicted),
            }
        )
    return pd.DataFrame(rows).round(6)


def calculate_vif(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate VIF for the numerical regression predictors."""
    matrix = data[REGRESSION_NUMERIC].copy()
    matrix = matrix.fillna(matrix.median())
    rows = []
    for feature in REGRESSION_NUMERIC:
        other_features = [column for column in REGRESSION_NUMERIC if column != feature]
        r_squared = LinearRegression().fit(
            matrix[other_features], matrix[feature]
        ).score(matrix[other_features], matrix[feature])
        vif = np.inf if r_squared >= 1 else 1 / (1 - r_squared)
        rows.append(
            {
                "feature": feature,
                "vif": vif,
                "interpretation": "Potential concern" if vif >= 5 else "No strong concern",
            }
        )
    return pd.DataFrame(rows).round(4)


def run_pca_svd(
    data: pd.DataFrame, score_sample: int = 5_000, random_state: int = 3654
) -> dict[str, pd.DataFrame]:
    """Standardize the numerical features and run PCA/SVD."""
    matrix = SimpleImputer(strategy="median").fit_transform(data[PCA_FEATURES])
    scaled = StandardScaler().fit_transform(matrix)
    pca = PCA().fit(scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)

    components = pd.DataFrame(
        {
            "component": np.arange(1, len(PCA_FEATURES) + 1),
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_explained_variance": cumulative,
            "singular_value": pca.singular_values_,
        }
    )
    loadings = pd.DataFrame(
        pca.components_.T,
        index=PCA_FEATURES,
        columns=[f"PC{i}" for i in range(1, len(PCA_FEATURES) + 1)],
    ).reset_index(names="feature")

    sample_count = min(score_sample, len(data))
    sampled = data.sample(sample_count, random_state=random_state)
    sampled_positions = data.index.get_indexer(sampled.index)
    scores = pca.transform(scaled[sampled_positions])[:, :2]
    score_table = pd.DataFrame(scores, columns=["PC1", "PC2"])
    score_table["HIGH_EARNER"] = sampled["HIGH_EARNER"].to_numpy()

    summary = pd.DataFrame(
        [
            {
                "condition_number": pca.singular_values_[0] / pca.singular_values_[-1],
                "first_three_components_variance": cumulative[2],
            }
        ]
    )
    return {
        "components": components.round(6),
        "loadings": loadings.round(6),
        "scores": score_table.round(6),
        "summary": summary.round(6),
    }
