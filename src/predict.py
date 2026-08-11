from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data_processing import clean_raw_frame, target_and_features


def load_model(model_path: str | Path):
    return joblib.load(Path(model_path))


def predict_frame(model, frame: pd.DataFrame) -> np.ndarray:
    features, _ = target_and_features(frame, include_target=False)
    raw_predictions = model.predict(features)
    predictions = np.asarray(raw_predictions, dtype=float)
    return np.clip(predictions, 1.0, None)


def build_validation_predictions(model, validation_path: str | Path) -> pd.DataFrame:
    validation = clean_raw_frame(pd.read_csv(validation_path))
    predictions = predict_frame(model, validation)
    output = pd.DataFrame({"load_id": validation["load_id"].astype(str), "predicted_rate": predictions})
    return output


def build_december_predictions(model, december_path: str | Path) -> pd.DataFrame:
    december = clean_raw_frame(pd.read_csv(december_path))
    predictions = predict_frame(model, december)
    output = december.copy()
    output["predicted_rate"] = predictions
    columns = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    return output[columns]
