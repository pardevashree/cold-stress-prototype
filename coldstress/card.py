from pathlib import Path


# Generate a model card for each saved model version.
def write_model_card(version, metadata):
    metrics = metadata["metrics"]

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

The saved pipeline includes missing-value imputation,
feature scaling and the trained classifier.

## Data

- Source: Liu et al., personal thermal comfort dataset.
- Original observations: 3,843.
- Cleaned observations: 3,760.
- Participants: 14.
- Development participants: 11.
- Held-out participants: 3.
- Target: thermal sensation at or below -1.
- Dataset SHA-256: {metadata["data_sha256"]}

## Results

Held-out test performance:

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

## Limits

- The dataset contains only 14 participants.
- Cold observations represent a minority of the dataset.
- Some sensor measurements are missing.
- The predefined validation precision target was not met.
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
