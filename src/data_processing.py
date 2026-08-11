from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


TARGET_COLUMN = "posted_rate"
ID_COLUMN = "load_id"
DATE_COLUMN = "date"
CAT_COLUMNS = ["pickup", "delivery", "equipment"]
BASE_NUMERIC_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
]
FEATURE_NUMERIC_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "geo_distance_miles",
    "lat_diff",
    "lon_diff",
    "abs_lat_diff",
    "abs_lon_diff",
    "distance_gap",
    "distance_ratio",
    "month",
    "dayofweek",
    "dayofyear",
    "is_weekend",
    "is_month_start",
    "is_month_end",
]


@dataclass(frozen=True)
class DatasetSummary:
    name: str
    rows: int
    columns: list[str]
    missing_counts: dict[str, int]
    duplicate_ids: int | None
    duplicate_full_rows: int
    date_min: str | None = None
    date_max: str | None = None


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path))


def clean_raw_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()

    for column in BASE_NUMERIC_COLUMNS + ([TARGET_COLUMN] if TARGET_COLUMN in result.columns else []):
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    if DATE_COLUMN in result.columns:
        result[DATE_COLUMN] = pd.to_datetime(result[DATE_COLUMN], errors="coerce")

    if "weight" in result.columns:
        result.loc[result["weight"] <= 0, "weight"] = np.nan

    if ID_COLUMN in result.columns:
        result = result.drop_duplicates(subset=[ID_COLUMN]).reset_index(drop=True)

    return result


def haversine_miles(
    lat1: pd.Series,
    lon1: pd.Series,
    lat2: pd.Series,
    lon2: pd.Series,
) -> pd.Series:
    radius_miles = 3958.7613
    lat1_rad = np.radians(lat1.astype(float))
    lon1_rad = np.radians(lon1.astype(float))
    lat2_rad = np.radians(lat2.astype(float))
    lon2_rad = np.radians(lon2.astype(float))

    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    a = np.sin(delta_lat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(delta_lon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return pd.Series(radius_miles * c, index=lat1.index)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = clean_raw_frame(frame)

    for column in BASE_NUMERIC_COLUMNS:
        if column not in result.columns:
            result[column] = np.nan

    if DATE_COLUMN in result.columns:
        result["month"] = result[DATE_COLUMN].dt.month
        result["dayofweek"] = result[DATE_COLUMN].dt.dayofweek
        result["dayofyear"] = result[DATE_COLUMN].dt.dayofyear
        result["is_weekend"] = (result["dayofweek"] >= 5).astype(float)
        result["is_month_start"] = result[DATE_COLUMN].dt.is_month_start.astype(float)
        result["is_month_end"] = result[DATE_COLUMN].dt.is_month_end.astype(float)
    else:
        result["month"] = np.nan
        result["dayofweek"] = np.nan
        result["dayofyear"] = np.nan
        result["is_weekend"] = np.nan
        result["is_month_start"] = np.nan
        result["is_month_end"] = np.nan

    result["lat_diff"] = result["delivery_lat"] - result["pickup_lat"]
    result["lon_diff"] = result["delivery_lon"] - result["pickup_lon"]
    result["abs_lat_diff"] = result["lat_diff"].abs()
    result["abs_lon_diff"] = result["lon_diff"].abs()
    result["geo_distance_miles"] = haversine_miles(
        result["pickup_lat"],
        result["pickup_lon"],
        result["delivery_lat"],
        result["delivery_lon"],
    )
    result["distance_gap"] = result["distance"] - result["geo_distance_miles"]
    result["distance_ratio"] = result["distance"] / (result["geo_distance_miles"] + 1.0)

    return result


def split_by_date(frame: pd.DataFrame, validation_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    if DATE_COLUMN not in frame.columns:
        raise ValueError("date column is required for time-based splitting")

    ordered = frame.sort_values(DATE_COLUMN).reset_index(drop=True)
    unique_dates = pd.Index(ordered[DATE_COLUMN].dropna().sort_values().unique())
    if unique_dates.empty:
        raise ValueError("cannot split empty date series")

    cutoff_index = max(1, int(np.floor(len(unique_dates) * (1.0 - validation_fraction))))
    cutoff_index = min(cutoff_index, len(unique_dates) - 1)
    cutoff_date = pd.Timestamp(unique_dates[cutoff_index])

    train_frame = ordered[ordered[DATE_COLUMN] < cutoff_date].copy()
    validation_frame = ordered[ordered[DATE_COLUMN] >= cutoff_date].copy()

    if train_frame.empty or validation_frame.empty:
        midpoint = len(unique_dates) // 2
        cutoff_date = pd.Timestamp(unique_dates[midpoint])
        train_frame = ordered[ordered[DATE_COLUMN] < cutoff_date].copy()
        validation_frame = ordered[ordered[DATE_COLUMN] >= cutoff_date].copy()

    return train_frame.reset_index(drop=True), validation_frame.reset_index(drop=True), cutoff_date


def build_summary(name: str, frame: pd.DataFrame) -> DatasetSummary:
    missing_counts = {column: int(frame[column].isna().sum()) for column in frame.columns if frame[column].isna().any()}
    duplicate_ids = int(frame[ID_COLUMN].duplicated().sum()) if ID_COLUMN in frame.columns else None
    full_row_duplicates = int(frame.duplicated().sum())
    date_min = None
    date_max = None
    if DATE_COLUMN in frame.columns and frame[DATE_COLUMN].notna().any():
        dates = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
        if dates.notna().any():
            date_min = str(dates.min().date())
            date_max = str(dates.max().date())

    return DatasetSummary(
        name=name,
        rows=len(frame),
        columns=list(frame.columns),
        missing_counts=missing_counts,
        duplicate_ids=duplicate_ids,
        duplicate_full_rows=full_row_duplicates,
        date_min=date_min,
        date_max=date_max,
    )


def target_and_features(frame: pd.DataFrame, include_target: bool = True) -> tuple[pd.DataFrame, pd.Series | None]:
    engineered = engineer_features(frame)
    y = None
    if include_target and TARGET_COLUMN in engineered.columns:
        y = engineered[TARGET_COLUMN].copy()
    feature_frame = engineered.drop(columns=[TARGET_COLUMN], errors="ignore")
    return feature_frame, y
