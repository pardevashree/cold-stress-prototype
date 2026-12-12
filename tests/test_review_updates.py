import pandas as pd
import pytest
import yaml

from coldstress.card import assess_feasibility, get_validation_results
from coldstress.config import load_config
from coldstress.finalize import evaluate_test_baselines


# Verify that uppercase and lowercase fingerprints are accepted.
@pytest.mark.parametrize("uppercase", [True, False])
def test_fingerprint_normalization(tmp_path, uppercase):
    cfg = load_config()
    expected = cfg["data"]["expected_sha256"]

    cfg["data"]["expected_sha256"] = expected.upper() if uppercase else expected.lower()

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    result = load_config(path)

    assert result["data"]["expected_sha256"] == expected.lower()


# Verify that invalid fingerprints are still rejected.
@pytest.mark.parametrize("fingerprint", ["abc", "g" * 64, None])
def test_invalid_fingerprint(tmp_path, fingerprint):
    cfg = load_config()
    cfg["data"]["expected_sha256"] = fingerprint

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256"):
        load_config(path)


# Verify that held-out baseline metrics are calculated correctly.
def test_held_out_baselines():
    cfg = load_config()

    test = pd.DataFrame(
        {
            "cold": [0, 1, 1, 0],
            cfg["baselines"]["ankle_column"]: [30.0, 25.0, 26.0, 24.0],
        }
    )

    results = evaluate_test_baselines(test, cfg)

    majority = results["majority_baseline"]
    temperature = results["temperature_baseline"]

    assert majority["f1"] == 0.0
    assert majority["tn"] == 2
    assert majority["fn"] == 2

    assert temperature["tp"] == 2
    assert temperature["fp"] == 1
    assert temperature["tn"] == 1
    assert temperature["fn"] == 0
    assert temperature["f1"] == pytest.approx(0.8)


# Verify that a missing ankle measurement predicts not cold.
def test_temperature_baseline_missing_measurement():
    cfg = load_config()

    test = pd.DataFrame(
        {
            "cold": [1, 0],
            cfg["baselines"]["ankle_column"]: [float("nan"), 30.0],
        }
    )

    result = evaluate_test_baselines(test, cfg)

    assert result["temperature_baseline"]["fn"] == 1
    assert result["temperature_baseline"]["tn"] == 1


# Verify that the feasibility verdict responds to all criteria.
@pytest.mark.parametrize(
    "f1,precision,recall,expected",
    [
        (0.30, 0.30, 0.60, "Worth continuing"),
        (0.30, 0.15, 0.60, "Not feasible as stated"),
        (0.30, 0.30, 0.40, "Not feasible as stated"),
        (0.10, 0.30, 0.60, "Not feasible as stated"),
    ],
)
def test_dynamic_feasibility(f1, precision, recall, expected):
    cfg = load_config()

    validation = {
        "selected": {
            "mean_f1": f1,
            "mean_precision": precision,
            "mean_recall": recall,
        },
        "baselines": {
            "majority": {"mean_f1": 0.0},
            "temperature": {"mean_f1": 0.20},
        },
    }

    result = assess_feasibility(validation, cfg)

    assert result["verdict"] == expected


# Verify that validation results are retrieved correctly.
def test_validation_results(tmp_path):
    cfg = load_config()
    cfg["paths"]["reports"] = str(tmp_path)

    baselines = pd.DataFrame(
        [
            {
                "model": "majority",
                "feature_set": "baseline",
                "mean_f1": 0.0,
                "std_f1": 0.0,
                "mean_precision": 0.0,
                "mean_recall": 0.0,
            },
            {
                "model": "temperature",
                "feature_set": "baseline",
                "mean_f1": 0.20,
                "std_f1": 0.05,
                "mean_precision": 0.18,
                "mean_recall": 0.31,
            },
        ]
    )

    thresholds = pd.DataFrame(
        [
            {
                "model": cfg["model"]["selected_model"],
                "feature_set": cfg["model"]["selected_feature_set"],
                "threshold": cfg["model"]["decision_threshold"],
                "mean_f1": 0.23,
                "std_f1": 0.06,
                "mean_precision": 0.15,
                "mean_recall": 0.63,
            }
        ]
    )

    baselines.to_csv(tmp_path / "results.csv", index=False)
    thresholds.to_csv(tmp_path / "threshold_results.csv", index=False)

    result = get_validation_results(cfg)

    assert result["selected"]["mean_f1"] == pytest.approx(0.23)
    assert result["selected"]["std_f1"] == pytest.approx(0.06)
    assert result["baselines"]["temperature"]["mean_f1"] == 0.20
