import json
import os
import re
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from coldstress.config import load_config
from coldstress.features import add_delta_features
from coldstress.registry import model_hash


# Load and verify the requested model version.
@lru_cache(maxsize=4)
def load_model(version):
    if not re.fullmatch(r"v[0-9]{4,}", version):
        raise ValueError("Invalid model version.")

    cfg = load_config()
    folder = Path(cfg["paths"]["registry"]) / version

    model_path = folder / "model.joblib"
    metadata_path = folder / "metadata.json"

    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Model version {version} is unavailable.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    if model_hash(model_path) != metadata["model_sha256"]:
        raise ValueError("Model fingerprint mismatch.")

    model = joblib.load(model_path)

    return model, metadata


# Validate an individual sensor measurement.
def validate_sensor(value, name, minimum, maximum):
    if value is None or value == "":
        return np.nan

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc

    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite.")

    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")

    return number


# Predict cold sensation from eight sensor measurements.
def predict(
    hr_5,
    wrist_5,
    ankle_5,
    pant_5,
    hr_60,
    wrist_60,
    ankle_60,
    pant_60,
):
    cfg = load_config()
    settings = cfg["prediction"]

    # Read the model version from the environment or configuration.
    version = os.getenv("MODEL_VERSION", settings["default_version"])

    # Read sensor validation limits from configuration.
    hr_limits = settings["sensor_limits"]["heart_rate"]
    temp_limits = settings["sensor_limits"]["temperature"]

    hr_min = hr_limits["min"]
    hr_max = hr_limits["max"]
    temp_min = temp_limits["min"]
    temp_max = temp_limits["max"]

    values = {
        "mean.hr_5": validate_sensor(hr_5, "5-minute heart rate", hr_min, hr_max),
        "mean.WristT_5": validate_sensor(wrist_5, "5-minute wrist temperature", temp_min, temp_max),
        "mean.AnkleT_5": validate_sensor(ankle_5, "5-minute ankle temperature", temp_min, temp_max),
        "mean.PantT_5": validate_sensor(pant_5, "5-minute pant temperature", temp_min, temp_max),
        "mean.hr_60": validate_sensor(hr_60, "60-minute heart rate", hr_min, hr_max),
        "mean.WristT_60": validate_sensor(
            wrist_60, "60-minute wrist temperature", temp_min, temp_max
        ),
        "mean.AnkleT_60": validate_sensor(
            ankle_60, "60-minute ankle temperature", temp_min, temp_max
        ),
        "mean.PantT_60": validate_sensor(pant_60, "60-minute pant temperature", temp_min, temp_max),
    }

    if all(pd.isna(value) for value in values.values()):
        raise ValueError("At least one sensor measurement is required.")

    model, metadata = load_model(version)

    # Apply the same feature engineering used during training.
    X = pd.DataFrame([values])
    X = add_delta_features(X, metadata["settings"])
    X = X[metadata["feature_columns"]]

    probability = float(model.predict_proba(X)[0, 1])
    threshold = metadata["threshold"]

    return {
        "cold_probability": probability,
        "prediction": "Cold" if probability >= threshold else "Not cold",
        "threshold": threshold,
        "model_version": version,
        "missing_inputs": sum(pd.isna(value) for value in values.values()),
    }
