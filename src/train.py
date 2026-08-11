from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_processing import (
    CAT_COLUMNS,
    FEATURE_NUMERIC_COLUMNS,
    build_summary,
    clean_raw_frame,
    engineer_features,
    split_by_date,
    target_and_features,
)
from .evaluate import RegressionMetrics, compute_regression_metrics


RANDOM_STATE = 42


@dataclass(frozen=True)
class ModelResult:
    name: str
    metrics: RegressionMetrics
    estimator: Any


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, FEATURE_NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CAT_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_candidates() -> dict[str, tuple[Any, bool]]:
    return {
        "ridge": (Ridge(alpha=6.0), True),
        "elastic_net": (ElasticNet(alpha=0.002, l1_ratio=0.15, max_iter=10_000, random_state=RANDOM_STATE), True),
        "random_forest": (
            RandomForestRegressor(
                n_estimators=180,
                min_samples_leaf=4,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            False,
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingRegressor(
                learning_rate=0.08,
                max_depth=8,
                max_iter=240,
                min_samples_leaf=20,
                random_state=RANDOM_STATE,
            ),
            False,
        ),
    }


def build_pipeline(estimator: Any, scale_numeric: bool) -> TransformedTargetRegressor:
    preprocessor = build_preprocessor(scale_numeric=scale_numeric)
    regressor = Pipeline(
        [
            ("preprocess", preprocessor),
            ("model", estimator),
        ]
    )
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def fit_and_score_models(train_frame: pd.DataFrame, validation_frame: pd.DataFrame) -> list[ModelResult]:
    X_train, y_train = target_and_features(train_frame, include_target=True)
    X_validation, y_validation = target_and_features(validation_frame, include_target=True)
    if y_train is None or y_validation is None:
        raise ValueError("training data must include target column")

    results: list[ModelResult] = []
    for name, (estimator, scale_numeric) in build_model_candidates().items():
        model = build_pipeline(estimator, scale_numeric=scale_numeric)
        model.fit(X_train, y_train)
        raw_predictions = model.predict(X_validation)
        predictions = np.clip(np.asarray(raw_predictions, dtype=float), 1.0, None)
        metrics = compute_regression_metrics(y_validation, predictions)
        results.append(ModelResult(name=name, metrics=metrics, estimator=model))
    return results


def choose_best_model(results: list[ModelResult]) -> ModelResult:
    if not results:
        raise ValueError("no model results available")
    return sorted(results, key=lambda item: (item.metrics.rmse, item.metrics.mae))[0]


def train_final_model(train_frame: pd.DataFrame, model_name: str) -> Any:
    candidates = build_model_candidates()
    if model_name not in candidates:
        raise ValueError(f"unknown model: {model_name}")

    estimator, scale_numeric = candidates[model_name]
    model = build_pipeline(estimator, scale_numeric=scale_numeric)
    X_train, y_train = target_and_features(train_frame, include_target=True)
    if y_train is None:
        raise ValueError("training data must include target column")
    model.fit(X_train, y_train)
    return model


def run_training(
    train_path: str | Path,
    artifacts_dir: str | Path = "artifacts",
    validation_fraction: float = 0.2,
) -> dict[str, Any]:
    train_path = Path(train_path)
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw = clean_raw_frame(pd.read_csv(train_path))
    engineered = engineer_features(raw)
    train_split, validation_split, cutoff_date = split_by_date(engineered, validation_fraction=validation_fraction)

    results = fit_and_score_models(train_split, validation_split)
    best_result = choose_best_model(results)
    final_model = train_final_model(engineered, best_result.name)

    model_path = artifacts_dir / "final_model.joblib"
    joblib.dump(final_model, model_path)

    summary = {
        "cutoff_date": str(cutoff_date.date()),
        "train_rows": int(len(train_split)),
        "validation_rows": int(len(validation_split)),
        "model_path": str(model_path),
        "results": results,
        "best_model": best_result,
        "train_summary": build_summary("train", raw),
    }
    return summary
