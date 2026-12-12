# Cold Stress Model Card

## Intended use

This model estimates cold sensation from wearable sensor
measurements in previously unseen individuals.

It is a research feasibility prototype, not a medical
diagnostic tool or an occupational safety system.

## Model

- Version: v0001
- Algorithm: logistic_C_0.1
- Feature set: compact
- Number of features: 12
- Decision threshold: 0.5
- Random seed: 42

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
- Dataset SHA-256: 5cf458abe9bcf3dc607f8807f8e2502bcdde69c78a4affa9fbbca238233471c2

## Results

Held-out test performance:

| Metric | Value |
|---|---:|
| Accuracy | 0.5888 |
| Precision | 0.1303 |
| Recall | 0.7857 |
| F1-score | 0.2236 |
| ROC-AUC | 0.7551 |
| Average precision | 0.1739 |
| True negatives | 492 |
| False positives | 367 |
| False negatives | 15 |
| True positives | 55 |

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
