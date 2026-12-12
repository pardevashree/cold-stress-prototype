import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from coldstress.card import write_model_card
from coldstress.config import load_config
from coldstress.data import file_hash
from coldstress.evaluate import (
    calculate_metrics,
    majority_baseline,
    temperature_baseline,
)
from coldstress.models import build_models
from coldstress.prepare import get_data
from coldstress.registry import save_model
from coldstress.tracking import log_run

logger = logging.getLogger(__name__)


# Generate evaluation results for each held-out participant.
def save_participant_results(test, probabilities, predictions, cfg):
    evaluation = test.copy()
    evaluation["probability"] = probabilities
    evaluation["prediction"] = predictions

    results = []
    id_column = cfg["data"]["id_column"]

    for person, group in evaluation.groupby(id_column):
        metrics = calculate_metrics(
            group["cold"],
            group["prediction"],
            group["probability"],
        )

        results.append(
            {
                "participant": person,
                "observations": len(group),
                "cold_observations": int(group["cold"].sum()),
                **metrics,
            }
        )

    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(results)
    summary.to_csv(reports / "per_participant.csv", index=False)

    return summary


# Evaluate both fixed baselines on the held-out test observations.
def evaluate_test_baselines(test, cfg):
    majority_predictions = majority_baseline(test, cfg)
    temperature_predictions = temperature_baseline(test, cfg)

    return {
        "majority_baseline": calculate_metrics(test["cold"], majority_predictions),
        "temperature_baseline": calculate_metrics(test["cold"], temperature_predictions),
    }


# Train and evaluate only the previously selected model.
def finalize_model(cfg):
    dev, test, full_columns = get_data(cfg)

    settings = cfg["model"]
    model_name = settings["selected_model"]
    feature_set = settings["selected_feature_set"]
    threshold = settings["decision_threshold"]

    if feature_set == "compact":
        columns = cfg["features"]["compact_columns"]
    else:
        columns = full_columns

    model = build_models(cfg)[model_name]

    # Train using all development observations.
    logger.info("Training selected model: %s", model_name)
    model.fit(dev[columns], dev["cold"])

    # Evaluate the selected model on held-out participants.
    probabilities = model.predict_proba(test[columns])[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = calculate_metrics(test["cold"], predictions, probabilities)

    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)

    data_hash = file_hash(cfg["paths"]["raw_data"])

    # Record the final experiment immediately after evaluation.
    record = log_run(
        cfg,
        model_name=model_name,
        feature_set=feature_set,
        stage="final_evaluation",
        metrics=metrics,
        data_hash=data_hash,
        threshold=threshold,
    )

    # Evaluate the fixed baselines on exactly the same test rows.
    baseline_metrics = evaluate_test_baselines(test, cfg)

    # Record each held-out baseline evaluation.
    for baseline_name, baseline_result in baseline_metrics.items():
        log_run(
            cfg,
            model_name=baseline_name,
            feature_set="baseline",
            stage="final_baseline_evaluation",
            metrics=baseline_result,
            data_hash=data_hash,
        )

    final_results = {
        "run_id": record["run_id"],
        "model": model_name,
        "feature_set": feature_set,
        "feature_count": len(columns),
        "threshold": threshold,
        "development_rows": len(dev),
        "test_rows": len(test),
        "data_sha256": data_hash,
        "metrics": metrics,
        "baselines": baseline_metrics,
    }

    # Save the fitted pipeline and baseline results in a new version.
    version = save_model(
        model,
        cfg,
        columns,
        metrics,
        data_hash,
        test_baselines=baseline_metrics,
    )

    # Generate the model card from the saved metadata.
    metadata = json.loads((version / "metadata.json").read_text(encoding="utf-8"))

    write_model_card(version, metadata)

    final_results["version"] = version.name

    # Save the final evaluation report.
    (reports / "final.json").write_text(
        json.dumps(final_results, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    # Include identifiers and original labels for error investigation.
    investigation_columns = [
        cfg["data"]["id_column"],
        cfg["data"]["time_column"],
        cfg["data"]["target_column"],
    ]

    # Identify the ten worst predictions for error analysis.
    errors = test[investigation_columns + list(columns)].copy()

    errors["actual"] = test["cold"].to_numpy()
    errors["predicted"] = predictions
    errors["cold_probability"] = probabilities

    errors["absolute_error"] = np.abs(errors["actual"] - probabilities)

    errors["missing_features"] = test[columns].isna().sum(axis=1)

    worst = errors.sort_values("absolute_error", ascending=False).head(10)

    worst.to_csv(reports / "worst_predictions.csv", index=False)

    # Save performance for each held-out participant.
    save_participant_results(test, probabilities, predictions, cfg)

    # Display the final evaluation results.
    print("\nFinal held-out test results:")

    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    # Display the held-out baseline results.
    print("\nHeld-out baseline comparison:")

    for name, values in baseline_metrics.items():
        print(
            f"{name}: "
            f"F1={values['f1']:.4f}, "
            f"Precision={values['precision']:.4f}, "
            f"Recall={values['recall']:.4f}"
        )

    print(f"\nModel version: {version.name}")
    print("Final results and model card saved successfully.")
    print("Error analysis saved successfully.")
    print("Per-participant results saved successfully.")
    print("Final experiments recorded successfully.")

    return final_results


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    finalize_model(load_config())


if __name__ == "__main__":
    main()
