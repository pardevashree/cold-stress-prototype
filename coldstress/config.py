import os
from pathlib import Path

import yaml


# Load project settings and apply environment overrides.
def load_config(path="configs/base.yaml"):
    config_path = Path(os.getenv("CONFIG_PATH", path))

    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open(encoding="utf-8") as file:
        cfg = yaml.safe_load(file)

    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping.")

    required_sections = [
        "seed",
        "paths",
        "data",
        "split",
        "features",
        "model",
        "baselines",
    ]

    for section in required_sections:
        if section not in cfg:
            raise ValueError(f"Missing configuration section: {section}")

    # Allow project paths to be overridden without editing YAML.
    overrides = {
        "RAW_DATA_PATH": "raw_data",
        "REPORTS_PATH": "reports",
        "REGISTRY_PATH": "registry",
    }

    for variable, setting in overrides.items():
        if variable in os.environ:
            cfg["paths"][setting] = os.environ[variable]

    # Validate the main configuration settings.
    if not isinstance(cfg["seed"], int):
        raise ValueError("Seed must be an integer.")

    if cfg["split"]["n_folds"] < 2:
        raise ValueError("At least two folds are required.")

    if cfg["split"]["n_test_people"] < 1:
        raise ValueError("At least one test participant is required.")

    threshold = cfg["model"]["decision_threshold"]

    if not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be between 0 and 1.")

    # Validate and normalize the dataset fingerprint.
    fingerprint = cfg["data"]["expected_sha256"]

    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(c not in "0123456789abcdefABCDEF" for c in fingerprint)
    ):
        raise ValueError("Invalid expected SHA-256 fingerprint.")

    cfg["data"]["expected_sha256"] = fingerprint.lower()

    return cfg
