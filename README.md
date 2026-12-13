---
title: Cold Stress Prototype
emoji: ❄️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
---

# Early Cold-Stress Detection from Wearable Sensors

## AIGC 5005 — Final Project

AI Capstone Project Preparation | Humber Polytechnic

## 1. Project Overview

This project investigates whether wearable sensor measurements can predict cold sensation in previously unseen individuals.

The intended users are outdoor workers and safety supervisors. A future system could support decisions such as adding clothing layers or taking a warm break.

This project is a technical feasibility prototype, not a medical diagnostic tool or an occupational safety system.

### Research Question

Can wearable sensor data predict cold sensation in individuals who were not included in model training?

### Feasibility Verdict

**Not feasible as stated.**

The selected model detects many cold observations (validation recall 0.633) but does not meet the precision target set in SCOPE.md (0.146 against 0.25). Its mean validation F1 (0.229) is only 0.02 above the simple ankle-temperature rule (0.208), less than the fold-to-fold spread of about 0.06, and on the three held-out participants the rule scored higher (F1 0.2828 against 0.2236). More participants, better sensor data and external validation under realistic cold conditions are needed before this could be reconsidered.

## 2. Dataset

The project uses the public dataset from Liu et al. (2019), *Personal thermal comfort models with wearable sensors*.

- Source: https://doi.org/10.17632/6r9xpkxgjr.1
- Licence: CC BY 4.0
- Original observations: 3,843
- Original columns: 82
- Cleaned observations: 3,760
- Participants: 14
- Cold observations: 311 (8.3%)

The target is defined as `cold = 1` when `therm_sens <= -1.0`, and `cold = 0` otherwise.

Participant identifiers, survey responses and fixed personal characteristics are excluded from model inputs to reduce data leakage.

Further details are available in `DATA.md`.

## 3. Repository Structure

```text
cold-stress-prototype/
├── coldstress/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── prepare.py
│   ├── models.py
│   ├── evaluate.py
│   ├── train.py
│   ├── thresholds.py
│   ├── finalize.py
│   ├── tracking.py
│   ├── registry.py
│   ├── card.py
│   ├── predictor.py
│   └── retrain.py
├── configs/
│   └── base.yaml
├── data/raw/
├── registry/
├── reports/
├── tests/
├── app.py
├── environment.yml
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── SCOPE.md
├── DATA.md
├── REPORT.md
└── README.md
```

## 4. Installation

Clone the repository:

```bash
git clone https://github.com/pardevashree/cold-stress-prototype.git
cd cold-stress-prototype
```

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate coldstress
```

Main library versions:

| Library | Version |
|---|---|
| Python | 3.11 |
| NumPy | 1.26.4 |
| pandas | 2.2.3 |
| scikit-learn | 1.9.1 |
| PyTorch | 2.2.2 |
| Gradio | 6.33.0 |

NumPy and pandas are pinned to versions compatible with PyTorch 2.2.2.

## 5. Download the Dataset

Download `raw_data_Liu.csv` from:

https://doi.org/10.17632/6r9xpkxgjr.1

Create the raw data directory:

```bash
mkdir -p data/raw
```

Place the original CSV at:

```text
data/raw/raw_data_Liu.csv
```

Do not modify or resave the original file.

Expected SHA-256 fingerprint:

```text
5cf458abe9bcf3dc607f8807f8e2502bcdde69c78a4affa9fbbca238233471c2
```

The data loader automatically verifies the fingerprint and rejects missing or modified datasets.

The raw dataset is excluded from Git.

## 6. Training and Reproducibility

Run the complete training workflow with one command:

```bash
python -m coldstress.retrain
```

This command performs:

1. Grouped cross-validation and baseline comparison.
2. Model and feature-set comparison.
3. Decision threshold comparison.
4. Training of the previously selected model.
5. Held-out test evaluation.
6. Experiment tracking.
7. Versioned model storage and model card generation.
8. Numerical error-analysis report generation.

The selected model and decision threshold remain fixed during reproducibility runs.

Previous model versions are preserved.

## 7. Data Splitting and Leakage Prevention

The dataset is divided by participant rather than randomly by observation.

| Dataset | Participants | Observations | Cold observations |
|---|---:|---:|---:|
| Development | 11 | 2,831 | 241 |
| Held-out test | 3 | 929 | 70 |

Five-fold stratified grouped cross-validation is used on the development dataset with random seed 42.

All five folds contain both target classes, with no participant overlap between training and validation.

Missing-value imputation and feature scaling are fitted on training rows only.

The held-out test set was not used for model or threshold selection.

The three held-out participants were scored 3 times with the same frozen model and threshold (saved versions v0001, v0002 and v0003), to check reproducibility. The results were identical, and no model, feature or threshold decision was based on them.

## 8. Model Comparison

Three machine learning approaches were compared:

- Logistic Regression
- Random Forest
- PyTorch neural network

Two feature sets were evaluated:

- Full: 68 features.
- Compact: eight sensor measurements and four calculated delta features.

Two baselines were included:

- Always predict not cold.
- Predict cold when five-minute ankle temperature is below 28°C.

### Cross-validation Results

Representative configurations at threshold 0.5:

| Approach | Feature set | Mean F1 | F1 SD | Precision | Recall |
|---|---|---:|---:|---:|---:|
| Majority baseline | Baseline | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Temperature baseline | Baseline | 0.2078 | 0.0554 | 0.1804 | 0.3096 |
| Logistic Regression, C=10 | Full | 0.2368 | 0.0616 | 0.1586 | 0.5831 |
| Random Forest, depth=5 | Full | 0.2176 | 0.0835 | 0.1774 | 0.3840 |
| PyTorch | Full | 0.1979 | 0.0555 | 0.2030 | 0.2641 |
| Selected Logistic Regression, C=0.1 | Compact | 0.2294 | 0.0617 | 0.1462 | 0.6330 |

Complete results are available in `reports/results.csv` and `reports/cv_results.csv`.

### Model Selection

Logistic Regression with C=0.1, the compact feature set and a decision threshold of 0.5 was selected.

Its mean F1 is close to the highest-performing candidates relative to the variation across folds. It also provides higher recall than the leading full-feature models and requires fewer sensor inputs.

None of the tested threshold configurations achieved both the minimum precision of 25% and recall of 50%.

Threshold comparison results are available in `reports/threshold_results.csv`.

## 9. Final Held-Out Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.5888 |
| Precision | 0.1303 |
| Recall | 0.7857 |
| F1-score | 0.2236 |
| ROC-AUC | 0.7551 |
| Average precision | 0.1739 |

### Confusion Matrix

| Actual / Predicted | Not cold | Cold |
|---|---:|---:|
| Not cold | 492 (TN) | 367 (FP) |
| Cold | 15 (FN) | 55 (TP) |

The model detects 55 of 70 cold observations but produces 367 false alarms.

The precision requirement was not met. These results do not support reliable real-world deployment.

On the same three held-out participants, the simple ankle-temperature rule reached an F1 of 0.2828, higher than the selected model's 0.2236. With only three participants and 70 cold observations this is a noisy comparison, but it is consistent with the validation result, where the model's advantage over the rule (0.02) was smaller than the fold-to-fold spread. The selected model therefore did not beat the simple baseline on unseen people, which meets the "not feasible as stated" condition in SCOPE.md.

## 10. Error Analysis

The ten worst predictions were examined.

Two findings were identified:

- Low ankle temperature does not always correspond to perceived cold sensation.
- Seven of the ten worst predictions contained missing features, suggesting that sensor completeness may affect prediction quality.

These observations suggest possible explanations rather than confirmed causes.

Detailed evidence is available in:

- `reports/worst_predictions.csv`
- `reports/error_analysis.md`

Per-participant evaluation showed considerable variation in F1-score,
ranging from 0.0201 to 0.4024 across the three held-out individuals.
Detailed results are available in `reports/per_participant.csv`.

## 11. Model Registry and Experiment Tracking

The trained pipeline includes imputation, scaling and classification.

The registry contains:

- `registry/v0001/` — original trained model.
- `registry/v0002/` — reproducibility run.

Each version contains:

- `model.joblib`
- `metadata.json`
- `MODEL_CARD.md`

Metadata includes model settings, evaluation metrics, dataset fingerprint, model fingerprint and library versions.

The first complete tracked workflow produced 281 experiment records:

| Stage | Records |
|---|---:|
| Cross-validation | 70 |
| Threshold comparison | 210 |
| Final evaluation | 1 |
| Total | 281 |

Experiment history is stored in `reports/runs.jsonl`.

The final evaluation metrics and dataset fingerprints matched exactly between versions v0001 and v0002 in the local reproducibility check.

## 12. Application

Start the Gradio application locally:

```bash
python app.py
```

The default model version is `v0003`. To use another version, set the `MODEL_VERSION` environment variable (for example `MODEL_VERSION=v0001`).

The application uses eight sensor measurements:

| Measurement | Unit |
|---|---|
| 5-minute mean heart rate | bpm |
| 5-minute mean wrist temperature | °C |
| 5-minute mean ankle temperature | °C |
| 5-minute mean temperature near the lower leg | °C |
| 60-minute mean heart rate | bpm |
| 60-minute mean wrist temperature | °C |
| 60-minute mean ankle temperature | °C |
| 60-minute mean temperature near the lower leg | °C |

Four delta features are calculated automatically.

The prediction backend validates sensor inputs, verifies model integrity and returns the model score, prediction, threshold and version.

Individual missing measurements are accepted, but completely missing inputs are rejected.

The reported probability is an uncalibrated model score and should not be interpreted as a medical risk estimate.

### Prediction Performance

A local CPU prediction, including initial model loading and integrity
verification, completed in 0.5762 seconds, meeting the required
five-second limit.

Verification evidence is saved in `reports/prediction_check.txt`.

Sensor input limits and the default model version are defined in
`configs/base.yaml`. Supported environment variables are documented
in `.env.example`.

### Deployment

The application is not deployed on a Hugging Face Space, because Gradio Spaces required a paid plan at submission time and this project allows no paid hosting. It runs locally with `python app.py` (default model version v0003). Evidence: `reports/app_check.txt`.

## 13. Testing

Run the following checks:

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

The backend currently has 66 passing automated tests, covering:

- Data cleaning and target creation.
- Dataset integrity and missing files.
- Grouped splitting and reproducibility.
- Leakage prevention and imputation.
- Baseline predictions and evaluation metrics.
- Sensor input validation.
- Missing and invalid model versions.
- Prediction ranges.
- Versioned storage and experiment tracking.

### Fresh-clone verification

The backend was successfully verified from a fresh GitHub clone and a newly created Conda environment (earlier check, before the application was added).

- Automated tests: 54 passed.
- Ruff formatting: 24 files correctly formatted.
- Ruff linting: All checks passed.
- Single-command training: Completed successfully.
- Numerical reproducibility: All compared evaluation metrics remained identical.
- Model registry: Created `v0003` without overwriting previous versions.

Detailed verification evidence is available in [`reports/fresh_clone_check.txt`](reports/fresh_clone_check.txt).

The final integrated version (v0003, including the application) passed 66 tests with 26 files correctly formatted.

## 14. Limitations

- Only 14 individuals were included.
- Cold observations represent approximately 8.3% of the cleaned dataset.
- Sensor measurements contain missing values.
- The source data was collected in relatively mild environmental conditions.
- The label represents subjective thermal sensation, not hypothermia.
- The predefined precision target was not achieved.
- External generalization has not been established.

Further research should collect more diverse data from individuals working in colder environments.

## 15. Team Contributions

| Member | GitHub | Responsibilities |
|---|---|---|
| Devashree Paranjape | pardevashree | Initial project structure, scope, data documentation, data preparation and feature engineering |
| Arif Elshafea | arifelshafea | Data pipeline improvements, model development, evaluation, experiment tracking, registry, prediction backend, automated tests and technical documentation |
| Sara Aly | SaraAly2026 | Gradio application and deployment |

## 16. Demonstration Video

Video link: https://drive.google.com/file/d/15Pm496pa1P47I-EInMO3Hk3ZxrgZ8Lhu/view?usp=sharing

The video demonstrates the application running locally.

## 17. Sources and AI Assistance

- Liu et al. (2019), *Personal thermal comfort models with wearable sensors*. https://doi.org/10.17632/6r9xpkxgjr.1
- AIGC 5005 course materials and final project instructions.
- Scikit-learn documentation: https://scikit-learn.org/
- PyTorch documentation: https://pytorch.org/docs/
- Gradio documentation: https://www.gradio.app/docs
- OpenAI ChatGPT: used to assist with code development, debugging, testing and documentation.
- Anthropic Claude: used to explain concepts, plan the data preparation and review the wording of documentation. Team members checked all reported numbers against the saved result files.

## 18. Confidentiality

This project uses publicly available research data. No sponsor-owned data, credentials or confidential documents are included.