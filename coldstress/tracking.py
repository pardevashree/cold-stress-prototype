import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


# Record an experiment without overwriting previous runs.
def log_run(
    cfg,
    model_name,
    feature_set,
    stage,
    metrics,
    data_hash,
    fold=None,
    threshold=None,
):
    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)

    record = {
        "run_id": uuid4().hex,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "model": model_name,
        "feature_set": feature_set,
        "fold": fold,
        "threshold": threshold,
        "seed": cfg["seed"],
        "settings": cfg,
        "data_sha256": data_hash,
        "metrics": metrics,
    }

    log_path = reports / "runs.jsonl"

    with log_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, allow_nan=False) + "\n")

    logger.info("Experiment recorded: %s", record["run_id"])

    return record
