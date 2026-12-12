# Cold Stress Model Card

## Intended use

This model estimates cold sensation from wearable sensor
measurements in previously unseen individuals.

It is a research feasibility prototype, not a medical
diagnostic tool or an occupational safety system.

## Model

- Version: v0003
- Algorithm: logistic_C_0.1
- Feature set: compact
- Number of features: 12
- Decision threshold: 0.5
- Random seed: 42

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
- Target: thermal sensation at or below -1.0.
- Dataset SHA-256: 5cf458abe9bcf3dc607f8807f8e2502bcdde69c78a4affa9fbbca238233471c2

## Results

### Grouped cross-validation

| Approach | Mean F1 | F1 SD | Precision | Recall |
|---|---:|---:|---:|---:|
| Majority baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Temperature baseline | 0.2078 | 0.0554 | 0.1804 | 0.3096 |
| Selected model | 0.2294 | 0.0617 | 0.1462 | 0.6330 |

### Threshold selection

The selected threshold was 0.5.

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
| Exceed both baselines on validation F1 | Met |
| Mean validation precision >= 25% | Not met |
| Mean validation recall >= 50% | Met |

**Feasibility verdict: Not feasible as stated.**

### Held-out test performance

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

### Held-out baseline comparison

| Baseline | F1 | Precision | Recall |
|---|---:|---:|---:|
| majority_baseline | 0.0000 | 0.0000 | 0.0000 |
| temperature_baseline | 0.2828 | 0.1864 | 0.5857 |


## Limits

- The dataset contains only 14 participants.
- Cold observations represent a minority of the dataset.
- Some sensor measurements are missing.
- Validation precision criterion: Not met.
- Validation recall criterion: Met.
- Generalization to different populations and environments
  has not been established.
- Model probability scores should not be interpreted as
  calibrated medical risk estimates.
- Further data collection and external validation are
  required before real-world use.
