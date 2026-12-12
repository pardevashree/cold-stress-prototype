import pandas as pd


def delta_name(signal: str) -> str:
    return f"delta.{signal}"


def add_delta_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add delta = short-window value minus long-window value, per row.

    Uses only the same row, so it needs no personal calibration and
    cannot leak information from other rows or other people.
    """
    f = cfg["features"]
    stat, short, long_ = f["delta_stat"], f["short_window"], f["long_window"]
    out = df.copy()
    for sig in f["delta_signals"]:
        out[delta_name(sig)] = out[f"{stat}.{sig}_{short}"] - out[f"{stat}.{sig}_{long_}"]
    return out


def all_feature_columns(base_columns: list[str], cfg: dict) -> list[str]:
    """Original feature columns plus the delta columns, in one fixed order."""
    deltas = [delta_name(s) for s in cfg["features"]["delta_signals"]]
    return list(base_columns) + deltas


def build_imputer(cfg: dict):
    """Fills missing values. It learns the fill value from the data given to
    .fit(), so call fit on training rows only."""
    from sklearn.impute import SimpleImputer

    return SimpleImputer(strategy=cfg["model"]["impute_strategy"], keep_empty_features=True)
