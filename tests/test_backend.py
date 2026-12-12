import numpy as np
import pandas as pd
import pytest

from coldstress.config import load_config
from coldstress.data import (
    add_label,
    clean,
    feature_columns,
    file_hash,
    group_folds,
    load_raw,
    split_people,
)
from coldstress.evaluate import (
    calculate_metrics,
    majority_baseline,
    temperature_baseline,
)
from coldstress.features import add_delta_features, build_imputer
from coldstress.predictor import load_model, predict, validate_sensor
from coldstress.registry import create_version
from coldstress.tracking import log_run


# Provide the project configuration.
@pytest.fixture
def cfg():
    return load_config()


# Create synthetic observations for offline data tests.
@pytest.fixture
def sample_data(cfg):
    rows = []

    for person in range(14):
        for vote in range(10):
            row = {
                "ID": person,
                "Vote_time": pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=vote),
                "therm_sens": -2 if vote < 3 else 1,
            }

            for signal in cfg["features"]["delta_signals"]:
                row[f"mean.{signal}_5"] = 25.0
                row[f"mean.{signal}_60"] = 28.0

            rows.append(row)

    return pd.DataFrame(rows)


# Verify target creation at and around the threshold.
@pytest.mark.parametrize(
    "sensation, expected",
    [(-3, 1), (-1, 1), (-0.5, 0), (0, 0), (2, 0)],
)
def test_target_creation(cfg, sensation, expected):
    frame = pd.DataFrame({"therm_sens": [sensation]})
    result = add_label(frame, cfg)
    assert result["cold"].iloc[0] == expected


# Missing target observations must be removed.
def test_clean_missing_target(cfg, sample_data):
    sample_data.loc[0, "therm_sens"] = np.nan
    result = clean(sample_data, cfg)
    assert len(result) == len(sample_data) - 1


# Rows without any core sensor signals must be removed.
def test_clean_missing_sensors(cfg, sample_data):
    sample_data.loc[0, cfg["data"]["core_signals"]] = np.nan
    result = clean(sample_data, cfg)
    assert len(result) == len(sample_data) - 1


# Missing raw data must produce a clear error.
def test_missing_dataset(cfg, tmp_path):
    cfg["paths"]["raw_data"] = str(tmp_path / "missing.csv")

    with pytest.raises(FileNotFoundError, match="Raw data not found"):
        load_raw(cfg)


# A modified dataset must be rejected.
def test_invalid_fingerprint(cfg, tmp_path):
    path = tmp_path / "modified.csv"
    path.write_text("incorrect,data\n1,2\n")
    cfg["paths"]["raw_data"] = str(path)

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_raw(cfg)


# A valid dataset fingerprint must be accepted.
def test_valid_fingerprint(cfg, sample_data, tmp_path):
    path = tmp_path / "sample.csv"
    sample_data.to_csv(path, index=False)

    cfg["paths"]["raw_data"] = str(path)
    cfg["data"]["expected_sha256"] = file_hash(path)

    result = load_raw(cfg)
    assert len(result) == len(sample_data)


# Verify that participant IDs and survey labels are excluded.
@pytest.mark.parametrize(
    "column",
    ["ID", "Vote_time", "therm_sens", "cold", "therm_pref", "ColdSens"],
)
def test_leakage_columns(cfg, sample_data, column):
    sample_data[column] = 1
    columns = feature_columns(sample_data, cfg)
    assert column not in columns


# Held-out participants must not appear in development data.
def test_grouped_split(cfg, sample_data):
    cfg["split"]["min_test_cold_rows"] = 1
    labelled = add_label(sample_data, cfg)

    dev, test = split_people(labelled, cfg)

    assert not set(dev["ID"]) & set(test["ID"])
    assert test["ID"].nunique() == 3
    assert len(dev) + len(test) == len(labelled)


# The same seed must reproduce the same split.
def test_split_reproducibility(cfg, sample_data):
    cfg["split"]["min_test_cold_rows"] = 1
    labelled = add_label(sample_data, cfg)

    first_dev, first_test = split_people(labelled, cfg)
    second_dev, second_test = split_people(labelled, cfg)

    pd.testing.assert_frame_equal(first_dev, second_dev)
    pd.testing.assert_frame_equal(first_test, second_test)


# Cross-validation folds must keep participants separate.
def test_grouped_cross_validation(cfg, sample_data):
    labelled = add_label(sample_data, cfg)
    folds = list(group_folds(labelled, cfg))

    assert len(folds) == cfg["split"]["n_folds"]

    for tr, va in folds:
        train = labelled.iloc[tr]
        val = labelled.iloc[va]

        assert not set(train["ID"]) & set(val["ID"])
        assert train["cold"].nunique() == 2
        assert val["cold"].nunique() == 2


# Delta features must use short minus long measurements.
@pytest.mark.parametrize(
    "signal",
    ["hr", "WristT", "AnkleT", "PantT"],
)
def test_delta_features(cfg, sample_data, signal):
    result = add_delta_features(sample_data, cfg)
    assert result[f"delta.{signal}"].iloc[0] == -3.0


# Imputation must learn from training data only.
def test_imputation_no_leakage(cfg):
    train = pd.DataFrame({"sensor": [10.0, 20.0, np.nan]})
    val = pd.DataFrame({"sensor": [1000.0, np.nan]})

    imputer = build_imputer(cfg)
    imputer.fit(train)

    result = imputer.transform(val)

    assert imputer.statistics_[0] == 15.0
    assert result[1, 0] == 15.0


# Verify the four confusion matrix counts.
def test_confusion_matrix():
    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
    )

    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["tp"] == 1
    assert metrics["f1"] == 0.5


# The majority baseline must always predict not cold.
def test_majority_baseline(cfg):
    frame = pd.DataFrame({"sensor": [1, 2, 3]})
    assert majority_baseline(frame, cfg).tolist() == [0, 0, 0]


# Check the temperature threshold and missing-value behavior.
@pytest.mark.parametrize(
    "temperature, expected",
    [(27.9, 1), (28.0, 0), (30.0, 0), (np.nan, 0)],
)
def test_temperature_baseline(cfg, temperature, expected):
    frame = pd.DataFrame({"mean.AnkleT_5": [temperature]})
    assert temperature_baseline(frame, cfg)[0] == expected


# Reject invalid sensor measurements.
@pytest.mark.parametrize(
    "value",
    [-10, 251, "invalid", float("inf"), float("nan")],
)
def test_invalid_sensor(value):
    with pytest.raises(ValueError):
        validate_sensor(value, "Heart rate", 20, 250)


# Missing individual sensor measurements are accepted.
@pytest.mark.parametrize("value", [None, ""])
def test_missing_sensor(value):
    assert np.isnan(validate_sensor(value, "Heart rate", 20, 250))


# A valid model version must load successfully.
def test_model_loading():
    model, metadata = load_model("v0001")

    assert model is not None
    assert metadata["version"] == "v0001"
    assert len(metadata["feature_columns"]) == 12


# A nonexistent model must raise a clear error.
def test_missing_model():
    with pytest.raises(FileNotFoundError, match="unavailable"):
        load_model("v9999")


# Invalid model version strings must be rejected.
@pytest.mark.parametrize("version", ["bad", "../v0001", "v1"])
def test_invalid_version(version):
    with pytest.raises(ValueError, match="Invalid model version"):
        load_model(version)


# Predictions must be valid and consistent with the threshold.
@pytest.mark.parametrize(
    "values",
    [
        (72, 30, 25, 23, 75, 32, 28, 25),
        (80, 34, 33, 30, 78, 34, 33, 30),
        (None, 30, 25, 23, 75, 32, 28, 25),
    ],
)
def test_prediction_range(values, monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "v0001")
    result = predict(*values)

    probability = result["cold_probability"]

    assert 0 <= probability <= 1
    assert result["model_version"] == "v0001"

    expected = "Cold" if probability >= result["threshold"] else "Not cold"

    assert result["prediction"] == expected


# Completely missing inputs must be rejected.
def test_all_inputs_missing(monkeypatch):
    monkeypatch.setenv("MODEL_VERSION", "v0001")

    with pytest.raises(ValueError, match="At least one"):
        predict(*([None] * 8))


# New registry versions must not overwrite previous versions.
def test_registry_versions(tmp_path):
    first = create_version(tmp_path)
    second = create_version(tmp_path)

    assert first.name == "v0001"
    assert second.name == "v0002"
    assert first.exists()
    assert second.exists()


# Experiment tracking must preserve previous records.
def test_experiment_tracking(cfg, tmp_path):
    cfg["paths"]["reports"] = str(tmp_path)

    for _ in range(2):
        log_run(
            cfg,
            model_name="test_model",
            feature_set="compact",
            stage="test",
            metrics={"f1": 0.5},
            data_hash="test_hash",
        )

    records = (tmp_path / "runs.jsonl").read_text().splitlines()

    assert len(records) == 2
    assert records[0] != records[1]


# Verify environment variable overrides.
def test_environment_override(monkeypatch, tmp_path):
    monkeypatch.setenv("RAW_DATA_PATH", str(tmp_path / "sample.csv"))
    cfg = load_config()

    assert cfg["paths"]["raw_data"] == str(tmp_path / "sample.csv")


# A missing configuration file must be rejected.
def test_missing_config(monkeypatch, tmp_path):
    monkeypatch.setenv("CONFIG_PATH", str(tmp_path / "missing.yaml"))

    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_config()


# A configuration without required settings must be rejected.
def test_invalid_config(monkeypatch, tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("seed: 42\n")

    monkeypatch.setenv("CONFIG_PATH", str(path))

    with pytest.raises(ValueError, match="Missing configuration section"):
        load_config()


# Unexpected columns must never become model features.
@pytest.mark.parametrize(
    "column",
    ["future_temperature", "target_copy", "unknown_sensor"],
)
def test_unexpected_feature(cfg, sample_data, column):
    sample_data[column] = 1

    columns = feature_columns(sample_data, cfg)

    assert column not in columns
    assert "mean.hr_5" in columns
