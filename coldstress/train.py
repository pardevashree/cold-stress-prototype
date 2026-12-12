import logging
from pathlib import Path

import pandas as pd
from sklearn.base import clone

from coldstress.config import load_config
from coldstress.data import file_hash, group_folds
from coldstress.evaluate import (
    calculate_metrics,
    majority_baseline,
    temperature_baseline,
)
from coldstress.models import build_models
from coldstress.prepare import get_data
from coldstress.tracking import log_run

logger = logging.getLogger(__name__)


# Compare baselines and models using person-grouped cross-validation.
def compare_models(cfg, dev, full_columns):
    results = []
    data_hash = file_hash(cfg["paths"]["raw_data"])

    feature_sets = {
        "full": full_columns,
        "compact": cfg["features"]["compact_columns"],
    }

    models = build_models(cfg)
    threshold = cfg["model"]["decision_threshold"]

    for fold, (tr, va) in enumerate(group_folds(dev, cfg), start=1):
        train = dev.iloc[tr]
        val = dev.iloc[va]

        y_train = train["cold"]
        y_val = val["cold"]

        # Evaluate both baselines on the same validation rows.
        baselines = {
            "majority": majority_baseline(val, cfg),
            "temperature": temperature_baseline(val, cfg),
        }

        for name, predictions in baselines.items():
            metrics = calculate_metrics(y_val, predictions)

            # Record the baseline experiment.
            log_run(
                cfg,
                model_name=name,
                feature_set="baseline",
                stage="cross_validation",
                metrics=metrics,
                data_hash=data_hash,
                fold=fold,
            )

            results.append(
                {
                    "model": name,
                    "feature_set": "baseline",
                    "fold": fold,
                    **metrics,
                }
            )

        # Compare full and compact feature sets.
        for feature_name, columns in feature_sets.items():
            X_train = train[columns]
            X_val = val[columns]

            for name, estimator in models.items():
                logger.info(
                    "Fold %s | %s | %s",
                    fold,
                    feature_name,
                    name,
                )

                # Fit a fresh pipeline using training rows only.
                model = clone(estimator)
                model.fit(X_train, y_train)

                probabilities = model.predict_proba(X_val)[:, 1]
                predictions = (probabilities >= threshold).astype(int)

                metrics = calculate_metrics(y_val, predictions, probabilities)

                # Record the experiment immediately after evaluation.
                log_run(
                    cfg,
                    model_name=name,
                    feature_set=feature_name,
                    stage="cross_validation",
                    metrics=metrics,
                    data_hash=data_hash,
                    fold=fold,
                    threshold=threshold,
                )

                results.append(
                    {
                        "model": name,
                        "feature_set": feature_name,
                        "fold": fold,
                        **metrics,
                    }
                )

    return pd.DataFrame(results)


# Summarize validation performance and variation across folds.
def summarize_results(results):
    return (
        results.groupby(["model", "feature_set"])
        .agg(
            mean_f1=("f1", "mean"),
            std_f1=("f1", "std"),
            min_f1=("f1", "min"),
            max_f1=("f1", "max"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_accuracy=("accuracy", "mean"),
            mean_roc_auc=("roc_auc", "mean"),
            mean_average_precision=("average_precision", "mean"),
        )
        .reset_index()
        .sort_values("mean_f1", ascending=False)
    )


# Run model comparison and save validation results.
def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    cfg = load_config()

    # Keep the held-out test data untouched during model selection.
    dev, _, full_columns = get_data(cfg)

    results = compare_models(cfg, dev, full_columns)
    summary = summarize_results(results)

    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)

    results.to_csv(reports / "cv_results.csv", index=False)
    summary.to_csv(reports / "results.csv", index=False)

    print("\nCross-validation results:")
    print(summary.round(4).to_string(index=False))

    print("\nValidation results saved successfully.")
    print("Experiment history saved to reports/runs.jsonl.")


if __name__ == "__main__":
    main()
