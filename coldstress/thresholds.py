from pathlib import Path

import pandas as pd
from sklearn.base import clone

from coldstress.config import load_config
from coldstress.data import file_hash, group_folds
from coldstress.evaluate import calculate_metrics
from coldstress.models import build_models
from coldstress.prepare import get_data
from coldstress.tracking import log_run


# Compare decision thresholds using development data only.
def compare_thresholds(cfg):
    dev, _, full_columns = get_data(cfg)
    data_hash = file_hash(cfg["paths"]["raw_data"])

    feature_sets = {
        "full": full_columns,
        "compact": cfg["features"]["compact_columns"],
    }

    candidates = build_models(cfg)
    thresholds = cfg["model"]["threshold_candidates"]
    results = []

    for feature_set, columns in feature_sets.items():
        for name, estimator in candidates.items():
            if not name.startswith("logistic"):
                continue

            for fold, (tr, va) in enumerate(group_folds(dev, cfg), start=1):
                train = dev.iloc[tr]
                val = dev.iloc[va]

                # Fit preprocessing and model on training rows only.
                model = clone(estimator)
                model.fit(train[columns], train["cold"])

                probabilities = model.predict_proba(val[columns])[:, 1]

                for threshold in thresholds:
                    predictions = (probabilities >= threshold).astype(int)

                    metrics = calculate_metrics(val["cold"], predictions, probabilities)

                    # Record each threshold evaluation.
                    log_run(
                        cfg,
                        model_name=name,
                        feature_set=feature_set,
                        stage="threshold_comparison",
                        metrics=metrics,
                        data_hash=data_hash,
                        fold=fold,
                        threshold=threshold,
                    )

                    results.append(
                        {
                            "model": name,
                            "feature_set": feature_set,
                            "fold": fold,
                            "threshold": threshold,
                            **metrics,
                        }
                    )

    return pd.DataFrame(results)


# Summarize threshold performance across validation folds.
def main():
    cfg = load_config()
    results = compare_thresholds(cfg)

    summary = (
        results.groupby(["model", "feature_set", "threshold"])
        .agg(
            mean_f1=("f1", "mean"),
            std_f1=("f1", "std"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
        )
        .reset_index()
    )

    # Check the predefined success criteria.
    summary["meets_target"] = (summary["mean_precision"] >= cfg["model"]["minimum_precision"]) & (
        summary["mean_recall"] >= cfg["model"]["minimum_recall"]
    )

    summary = summary.sort_values(
        ["meets_target", "mean_f1"],
        ascending=False,
    )

    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)

    # Save detailed and summarized threshold results.
    results.to_csv(reports / "threshold_folds.csv", index=False)
    summary.to_csv(reports / "threshold_results.csv", index=False)

    print("\nTop 10 threshold configurations:")
    print(summary.head(10).round(4).to_string(index=False))

    print("\nConfigurations meeting both targets:")
    print(summary["meets_target"].sum())

    print("\nThreshold results and experiment history saved.")


if __name__ == "__main__":
    main()
