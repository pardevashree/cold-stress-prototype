"""One place that gives model builders ready-to-use data.

Everything that is easy to get wrong is done here: the label, the delta
features, the person-grouped folds and the median fill (fitted on training
rows only).
"""

import pandas as pd

from coldstress.config import load_config
from coldstress.data import group_folds, load_split
from coldstress.features import add_delta_features, all_feature_columns, build_imputer


def get_data(cfg: dict | None = None):
    """Return (dev, test, feature_columns). Do not use `test` until the end."""
    cfg = cfg or load_config()
    dev, test, base_cols = load_split(cfg)
    dev, test = add_delta_features(dev, cfg), add_delta_features(test, cfg)
    return dev, test, all_feature_columns(base_cols, cfg)


def _fill(imputer, frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return pd.DataFrame(imputer.transform(frame[cols]), columns=cols, index=frame.index)


def cv_folds(dev: pd.DataFrame, cols: list[str], cfg: dict):
    """Yield (fold, X_train, y_train, X_val, y_val) with no missing values.

    The median is learned from the training part of each fold only.
    Whole people are in either train or validation, never both.
    """
    for fold, (tr, va) in enumerate(group_folds(dev, cfg)):
        train, val = dev.iloc[tr], dev.iloc[va]
        imputer = build_imputer(cfg).fit(train[cols])
        yield (
            fold,
            _fill(imputer, train, cols),
            train["cold"],
            _fill(imputer, val, cols),
            val["cold"],
        )


def final_train_test(dev: pd.DataFrame, test: pd.DataFrame, cols: list[str], cfg: dict):
    """Return (X_dev, y_dev, X_test, y_test). Use ONCE, for the chosen model only."""
    imputer = build_imputer(cfg).fit(dev[cols])
    return _fill(imputer, dev, cols), dev["cold"], _fill(imputer, test, cols), test["cold"]
