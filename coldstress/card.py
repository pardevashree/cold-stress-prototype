from pathlib import Path

import numpy as np
import pandas as pd


# Collect validation results for the selected model and both baselines.
def get_validation_results(cfg):
    reports = Path(cfg["paths"]["reports"])

    results = pd.read_csv(reports / "results.csv")
    thresholds = pd.read_csv(reports / "threshold_results.csv")

    settings = cfg["model"]

    selected = thresholds[
        (thresholds["model"] == settings["selected_model"])
        & (thresholds["feature_set"] == settings["selected_feature_set"])
        & np.isclose(
            thresholds["threshold"],
            settings["decision_threshold"],
        )
    ]

    if len(selected) != 1:
        raise ValueError(
            "Could not find the selected model and threshold in the validation results."
        )

    selected = selected.iloc[0]

    baselines = {}

    for name in ["majority", "temperature"]:
        row = results[(results["model"] == name) & (results["feature_set"] == "baseline")]

        if len(row) != 1:
            raise ValueError(f"Could not find validation results for {name}.")

        row = row.iloc[0]

        baselines[name] = {
            "mean_f1": float(row["mean_f1"]),
            "std_f1": float(row["std_f1"]),
            "mean_precision": float(row["mean_precision"]),
            "mean_recall": float(row["mean_recall"]),
        }

    return {
        "selected": {
            "mean_f1": float(selected["mean_f1"]),
            "std_f1": float(selected["std_f1"]),
            "mean_precision": float(selected["mean_precision"]),
            "mean_recall": float(selected["mean_recall"]),
        },
        "baselines": baselines,
    }


# Determine feasibility using the predefined validation criteria.
def assess_feasibility(validation, cfg):
    selected = validation["selected"]
    baselines = validation["baselines"]
    settings = cfg["model"]

    beats_baselines = all(
        selected["mean_f1"] > baseline["mean_f1"] for baseline in baselines.values()
    )

    meets_precision = selected["mean_precision"] >= settings["minimum_precision"]

    meets_recall = selected["mean_recall"] >= settings["minimum_recall"]

    feasible = beats_baselines and meets_precision and meets_recall

    return {
        "verdict": ("Worth continuing" if feasible else "Not feasible as stated"),
        "beats_baselines": beats_baselines,
        "meets_precision": meets_precision,
        "meets_recall": meets_recall,
    }


# Generate a model card for each saved model version.
def write_model_card(version, metadata):
    metrics = metadata["metrics"]
    cfg = metadata["settings"]

    validation = get_validation_results(cfg)
    selected = validation["selected"]
    majority = validation["baselines"]["majority"]
    temperature = validation["baselines"]["temperature"]

    feasibility = assess_feasibility(validation, cfg)

    minimum_precision = cfg["model"]["minimum_precision"]
    minimum_recall = cfg["model"]["minimum_recall"]

    # Convert the success criteria into readable statements.
    baseline_status = "Met" if feasibility["beats_baselines"] else "Not met"
    precision_status = "Met" if feasibility["meets_precision"] else "Not met"
    recall_status = "Met" if feasibility["meets_recall"] else "Not met"

    # Retrieve the held-out baseline results.
    test_baselines = metadata.get("test_baselines", {})

    baseline_rows = ""

    for name, values in test_baselines.items():
        baseline_rows += (
            f"| {name} | {values['f1']:.4f} | "
            f"{values['precision']:.4f} | "
            f"{values['recall']:.4f} |\n"
        )

    if baseline_rows:
        baseline_section = (
            "| Baseline | F1 | Precision | Recall |\n|---|---:|---:|---:|\n" + baseline_rows
        )
    else:
        baseline_section = "Held-out baseline results unavailable."

    # Format validation table rows.
    def format_row(values):
        return " | ".join(
            f"{values[key]:.4f}"
            for key in (
                "mean_f1",
                "std_f1",
                "mean_precision",
                "mean_recall",
            )
        )

    majority_row = format_row(majority)
    temperature_row = format_row(temperature)
    selected_row = format_row(selected)

    content = f"""# Cold Stress Model Card

## Intended use

This model estimates cold sensation from wearable sensor
measurements in previously unseen individuals.

It is a research feasibility prototype, not a medical
diagnostic tool or an occupational safety system.

## Model

- Version: {metadata["version"]}
- Algorithm: {metadata["model_name"]}
- Feature set: {metadata["feature_set"]}
- Number of features: {len(metadata["feature_columns"])}
- Decision threshold: {metadata["threshold"]}
- Random seed: {metadata["seed"]}

The saved pipeline includes fitted preprocessing
and the trained classifier.

## Data

- Source: Liu et al., personal thermal comfort dataset.
- Dataset DOI: 10.17632/6r9xpkxgjr.1.
- Original observations: 3,843.
- Cleaned observations: 3,760.
- Participants: 14.
- Development participants: 11.
- Held-out participants: 3.
- Target: thermal sensation at or below {cfg["data"]["cold_threshold"]}.
- Dataset SHA-256: {metadata["data_sha256"]}

## Results

### Grouped cross-validation

| Approach | Mean F1 | F1 SD | Precision | Recall |
|---|---:|---:|---:|---:|
| Majority baseline | {majority_row} |
| Temperature baseline | {temperature_row} |
| Selected model | {selected_row} |

### Threshold selection

The selected threshold was {metadata["threshold"]}.

Thresholds were compared using development data only,
with attention to F1, precision and recall.

The compact Logistic Regression configuration was selected
because it provided competitive validation F1, higher recall
than the leading full-feature configurations at threshold 0.5,
and fewer required sensor measurements.

The held-out test results were not used for model or
threshold selection.

### Success criteria

| Criterion | Result |
|---|---|
| Exceed both baselines on validation F1 | {baseline_status} |
| Mean validation precision >= {minimum_precision:.0%} | {precision_status} |
| Mean validation recall >= {minimum_recall:.0%} | {recall_status} |

**Feasibility verdict: {feasibility["verdict"]}.**

### Held-out test performance

| Metric | Value |
|---|---:|
| Accuracy | {metrics["accuracy"]:.4f} |
| Precision | {metrics["precision"]:.4f} |
| Recall | {metrics["recall"]:.4f} |
| F1-score | {metrics["f1"]:.4f} |
| ROC-AUC | {metrics["roc_auc"]:.4f} |
| Average precision | {metrics["average_precision"]:.4f} |
| True negatives | {metrics["tn"]} |
| False positives | {metrics["fp"]} |
| False negatives | {metrics["fn"]} |
| True positives | {metrics["tp"]} |

### Held-out baseline comparison

{baseline_section}

## Limits

- The dataset contains only 14 participants.
- Cold observations represent a minority of the dataset.
- Some sensor measurements are missing.
- Validation precision criterion: {precision_status}.
- Validation recall criterion: {recall_status}.
- Generalization to different populations and environments
  has not been established.
- Model probability scores should not be interpreted as
  calibrated medical risk estimates.
- Further data collection and external validation are
  required before real-world use.
"""

    path = Path(version) / "MODEL_CARD.md"
    path.write_text(content, encoding="utf-8")

    return path
