import hashlib
import json
import logging
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

logger = logging.getLogger(__name__)


# Calculate the SHA-256 fingerprint of a saved model.
def model_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Create a new registry version without overwriting older models.
def create_version(registry_path):
    root = Path(registry_path)
    root.mkdir(parents=True, exist_ok=True)

    versions = [
        int(path.name[1:])
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith("v") and path.name[1:].isdigit()
    ]

    number = max(versions, default=0) + 1
    version = root / f"v{number:04d}"
    version.mkdir(exist_ok=False)

    return version


# Save the fitted model pipeline and its metadata.
def save_model(
    model,
    cfg,
    columns,
    metrics,
    data_hash,
    test_baselines=None,
):
    # Import PyTorch only when saving training metadata.
    import torch

    version = create_version(cfg["paths"]["registry"])

    model_path = version / "model.joblib"
    joblib.dump(model, model_path)

    metadata = {
        "version": version.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": cfg["model"]["selected_model"],
        "feature_set": cfg["model"]["selected_feature_set"],
        "feature_columns": list(columns),
        "threshold": cfg["model"]["decision_threshold"],
        "seed": cfg["seed"],
        "settings": cfg,
        "metrics": metrics,
        "test_baselines": test_baselines or {},
        "data_sha256": data_hash,
        "model_sha256": model_hash(model_path),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "torch": torch.__version__,
            "joblib": joblib.__version__,
        },
    }

    with (version / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, allow_nan=False)

    logger.info("Model saved in %s", version)

    return version
