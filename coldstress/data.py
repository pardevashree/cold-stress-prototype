import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from coldstress.config import load_config


def file_hash(path: str) -> str:
    """SHA-256 fingerprint of the raw data file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(cfg: dict) -> pd.DataFrame:
    path = Path(cfg["paths"]["raw_data"])

    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. Download it from "
            "https://doi.org/10.17632/6r9xpkxgjr.1 and put it there."
        )

    # Verify the original dataset before loading it.
    expected_hash = cfg["data"]["expected_sha256"]
    actual_hash = file_hash(str(path))

    if actual_hash != expected_hash:
        raise ValueError("Dataset fingerprint mismatch. Please use the original dataset.")

    df = pd.read_csv(path)
    df[cfg["data"]["time_column"]] = pd.to_datetime(df[cfg["data"]["time_column"]])

    return df


def add_label(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """cold = 1 when the person's own vote is 'slightly cool' or colder."""
    d = cfg["data"]
    out = df.copy()
    out["cold"] = (out[d["target_column"]] <= d["cold_threshold"]).astype(int)

    return out


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Clean observations before creating the binary target.

    1. Drop rows without a target.
    2. Drop rows where ALL core body signals are missing.
    3. Sort by person and time.

    Outliers are retained because low skin temperatures
    may contain meaningful information.
    """
    d = cfg["data"]

    out = df.dropna(subset=[d["target_column"]])
    out = out.dropna(subset=d["core_signals"], how="all")

    return out.sort_values([d["id_column"], d["time_column"]]).reset_index(drop=True)


def feature_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Select approved sensor and weather features only."""
    d = cfg["data"]

    not_features = (
        set(d["drop_columns"])
        | set(d["drop_sparse_columns"])
        | {
            d["id_column"],
            d["time_column"],
            d["target_column"],
            "cold",
        }
    )

    approved = set()

    # Approved environmental measurements.
    for signal in ("Temperature", "Humidity", "Winvel", "Solar"):
        for window in (60, 480):
            for stat in ("mean", "grad", "sd"):
                approved.add(f"{stat}.{signal}_{window}")

    # Approved body sensor and activity measurements.
    for signal in ("hr", "WristT", "AnkleT", "PantT", "act"):
        for window in (5, 15, 60):
            for stat in ("mean", "grad", "sd"):
                approved.add(f"{stat}.{signal}_{window}")

    # Reject unexpected columns and preserve the original feature order.
    return [col for col in df.columns if col in approved and col not in not_features]


def split_people(df: pd.DataFrame, cfg: dict):
    """Pick the test people once (fixed seed).

    Returns (dev_df, test_df).
    Whole people go to test, so no person appears in both sets.
    """
    s, d = cfg["split"], cfg["data"]

    ids = np.array(sorted(df[d["id_column"]].unique()))
    rng = np.random.default_rng(cfg["seed"])

    cold_by_id = df.groupby(d["id_column"])["cold"].sum()

    for _ in range(1000):
        test_ids = rng.choice(
            ids,
            size=s["n_test_people"],
            replace=False,
        )

        if cold_by_id[test_ids].sum() >= s["min_test_cold_rows"]:
            break
    else:
        raise RuntimeError("Could not find test people with enough cold rows.")

    is_test = df[d["id_column"]].isin(test_ids)

    return (
        df[~is_test].reset_index(drop=True),
        df[is_test].reset_index(drop=True),
    )


def group_folds(dev: pd.DataFrame, cfg: dict):
    """Yield (train_idx, val_idx).

    Each person is in only one side, and cold rows are
    spread across folds as evenly as possible.
    """
    sgk = StratifiedGroupKFold(
        n_splits=cfg["split"]["n_folds"],
        shuffle=True,
        random_state=cfg["seed"],
    )

    groups = dev[cfg["data"]["id_column"]]

    yield from sgk.split(dev, dev["cold"], groups)


def load_split(cfg: dict | None = None):
    cfg = cfg or load_config()

    # Clean the data before creating the binary target.
    df = add_label(clean(load_raw(cfg), cfg), cfg)

    dev, test = split_people(df, cfg)

    return dev, test, feature_columns(df, cfg)
