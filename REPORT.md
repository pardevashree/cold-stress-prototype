# Early Cold-Stress Detection from Wearable Sensors: Technical Report

**Course:** AIGC 5005 — AI Capstone Project Preparation  
**Institution:** Humber Polytechnic  
**Team:** Arif Elshafea, Devashree Paranjape and Sara Aly

## Summary

**Verdict: Not feasible as stated.**

The selected Logistic Regression model achieved a mean validation F1-score of 0.2294, exceeding both baselines, but its validation precision of 14.62% did not meet the predefined requirement of 25%. On three unseen participants, the model detected 55 of 70 cold observations, achieving 78.57% recall, but produced 367 false positives. Additional participants, improved sensor data quality and validation under realistic cold working conditions are required before considering real-world deployment.

## Problem and capstone link

Outdoor workers may experience cold conditions for extended periods. A wearable sensor system could potentially help workers and safety supervisors identify early signs of cold discomfort and consider preventive actions, such as adding clothing layers or taking a warm break.

The technical assumption investigated in this prototype is whether wearable sensor measurements can predict cold sensation in individuals who were not included in model training.

Our research question is:

**Can wearable sensor data predict cold sensation in unseen individuals?**

A missed cold observation could delay a preventive action, while frequent false alarms could reduce user confidence in the system.

This project investigates technical feasibility rather than developing a complete occupational safety system. The model predicts subjective cold sensation, not hypothermia or clinically measured cold stress.

## Data availability and quality

The dataset was obtained from Liu et al. (2019), *Personal thermal comfort models with wearable sensors*, available through Mendeley Data under the CC BY 4.0 licence.

| Dataset characteristic | Value |
|---|---:|
| Original observations | 3,843 |
| Original columns | 82 |
| Participants | 14 |
| Removed observations | 83 |
| Cleaned observations | 3,760 |
| Cold observations | 311 |
| Cold class proportion | 8.3% |

Each observation represents a participant's thermal sensation vote together with wearable sensor and environmental measurements collected before the vote.

The binary target was defined as cold when `therm_sens <= -1.0`, and not cold otherwise. This definition was established before model training and remained unchanged.

### Data quality

The dataset contains missing sensor measurements. Heart rate is particularly affected, with approximately 30% of five-minute measurements missing in the development data.

| Sensor | Five-minute missing values | Sixty-minute missing values |
|---|---:|---:|
| Heart rate | 30.13% | 24.09% |
| Wrist temperature | 7.95% | 7.67% |
| Ankle temperature | 4.45% | 4.20% |
| Lower-leg air temperature | 8.41% | 8.16% |

Missing target values and observations without any configured core body measurements are removed. Remaining missing feature values are handled using median imputation.

The original dataset is excluded from GitHub. Its SHA-256 fingerprint is automatically verified before loading and recorded in experiment logs and model metadata.

### Bias and limitations

Although the cleaned dataset contains 3,760 observations, these observations come from only 14 individuals. Repeated observations from the same individual are not independent.

The data was collected under relatively mild environmental conditions and does not represent extreme cold or an occupational setting.

Thermal sensation is also subjective. Different individuals may report different levels of cold sensation under similar environmental conditions.

The dataset does not contain direct medical measurements of cold stress or hypothermia.

## Approach and why

### Data splitting

A person-grouped split was used instead of a random observation-level split. Randomly distributing observations from the same person between training and testing could produce misleading results because the model might learn individual characteristics.

| Dataset | Participants | Observations | Cold observations |
|---|---:|---:|---:|
| Development | 11 | 2,831 | 241 |
| Held-out test | 3 | 929 | 70 |

Five-fold stratified grouped cross-validation was performed on the development dataset.

All five folds contained both target classes, with no participant overlap between training and validation.

Random seed 42 was used for reproducibility. The original held-out evaluation was performed only after the model, feature set and decision threshold had been selected.

### Feature selection and leakage prevention

Two feature sets were evaluated:

- Full feature set: 68 features, including wearable measurements, environmental measurements and four calculated delta features.
- Compact feature set: 12 features, consisting of eight original sensor measurements and four calculated delta features.

The compact feature set uses five-minute and sixty-minute averages of heart rate, wrist temperature, ankle temperature and lower-leg air temperature.

Delta features represent the difference between the five-minute and sixty-minute averages.

Participant identifiers, target-related survey responses and fixed personal characteristics were excluded to reduce leakage and the risk of learning individual identities. Detailed reasons for excluded features are recorded in `DATA.md`.

Median imputation and feature scaling were fitted only on training observations within each cross-validation fold. The fitted preprocessing is saved together with the final classifier.

### Models and framework selection

Three approaches were compared:

| Approach | Reason |
|---|---|
| Logistic Regression | Simple classical model suitable for binary classification |
| Random Forest | Evaluates whether nonlinear relationships improve performance |
| PyTorch neural network | Evaluates whether a neural network provides an advantage over classical models |

Logistic Regression and Random Forest used scikit-learn. The neural network was implemented in PyTorch with two hidden layers containing 32 and 16 neurons.

Class imbalance was addressed through balanced class weights in the classical models and weighted binary cross-entropy in the neural network.

Three regularization settings were evaluated for Logistic Regression, and two tree-depth settings were evaluated for Random Forest.

All approaches were evaluated on the same cross-validation folds.

### Model selection

Logistic Regression with C=0.1, the compact feature set and a decision threshold of 0.5 was selected.

The leading Logistic Regression configurations had similar mean F1-scores relative to their variation across folds. The compact model provided higher recall than the leading full-feature configurations at threshold 0.5, while requiring fewer sensor measurements.

The PyTorch neural network did not provide an improvement in mean F1. Therefore, the simpler classical model was preferred.

## Baseline and final results

### Success criteria

The criteria established before model training were:

- Exceed the majority-class baseline.
- Exceed the ankle-temperature baseline.
- Achieve at least 50% mean validation recall.
- Achieve at least 25% mean validation precision.

F1-score was selected as the primary comparison metric because the cold class represents only 8.3% of observations. Accuracy alone would be misleading for this imbalanced classification problem.

### Baseline and model comparison

The following results represent five-fold person-grouped cross-validation at a decision threshold of 0.5.

| Approach | Features | Mean F1 | F1 SD | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Majority baseline | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Temperature baseline | 1 | 0.2078 | 0.0554 | 0.1804 | 0.3096 |
| Logistic Regression, C=10 | 68 | 0.2368 | 0.0616 | 0.1586 | 0.5831 |
| Logistic Regression, C=0.1 | 68 | 0.2366 | 0.0580 | 0.1564 | 0.5961 |
| Random Forest, depth=5 | 68 | 0.2176 | 0.0835 | 0.1774 | 0.3840 |
| PyTorch | 68 | 0.1979 | 0.0555 | 0.2030 | 0.2641 |
| Selected Logistic Regression, C=0.1 | 12 | 0.2294 | 0.0617 | 0.1462 | 0.6330 |

The complete comparison of all candidates is available in `reports/results.csv` and `reports/cv_results.csv`.

The temperature baseline predicts cold when the five-minute ankle temperature is below 28°C. Missing ankle measurements produce a not-cold baseline prediction, which is a limitation of this simple rule.

The selected model exceeded both baselines on mean F1. However, the improvement over the temperature baseline was small relative to the observed variation across folds.

The selected model's validation F1 ranged from 0.1575 to 0.3077, demonstrating uncertainty across different groups of participants.

### Decision threshold comparison

Seven decision thresholds, ranging from 0.3 to 0.9, were evaluated for the Logistic Regression candidates using development data only.

| Configuration | Threshold | Mean F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Full Logistic Regression, C=0.1 | 0.6 | 0.2426 | 0.1860 | 0.4402 |
| Full Logistic Regression, C=10 | 0.5 | 0.2368 | 0.1586 | 0.5831 |
| Compact Logistic Regression, C=0.1 | 0.5 | 0.2294 | 0.1462 | 0.6330 |

None of the tested threshold configurations achieved both predefined precision and recall requirements.

The compact model with threshold 0.5 was retained because it provided higher recall and simpler application inputs while maintaining a similar F1-score.

Complete threshold results are saved in `reports/threshold_results.csv`.

### Final held-out evaluation

The selected model was trained using all development observations and evaluated on the three held-out participants.

| Metric | Result |
|---|---:|
| Accuracy | 0.5888 |
| Precision | 0.1303 |
| Recall | 0.7857 |
| F1-score | 0.2236 |
| ROC-AUC | 0.7551 |
| Average precision | 0.1739 |

#### Confusion matrix

| Actual / Predicted | Not cold | Cold |
|---|---:|---:|
| Not cold | 492 (TN) | 367 (FP) |
| Cold | 15 (FN) | 55 (TP) |

The model detected 55 of the 70 actual cold observations. However, only approximately 13% of its cold predictions were correct.

The high number of false positives limits the usefulness of the prototype for real-world warning decisions.

The held-out results were not used to change the selected model or decision threshold.

### Error analysis

The ten worst predictions were examined using the absolute difference between the actual binary label and the predicted cold probability.

Two findings were identified:

**Finding 1: Low ankle temperature and false positives**

All ten worst predictions were false positives, with model scores ranging from 80.79% to 92.37%. Nine observations had five-minute ankle temperatures below 28°C, although their reported thermal sensation was not cold.

This suggests that low skin temperature does not always correspond to perceived cold sensation.

**Finding 2: Missing sensor measurements**

Seven of the ten worst predictions contained between two and five missing features. Missing measurements and median imputation may contribute to reduced prediction quality.

However, three incorrect predictions contained no missing features. Therefore, missing data alone cannot explain the errors.

These findings represent observed patterns and possible explanations, rather than confirmed causal relationships.

Detailed evidence is available in `reports/worst_predictions.csv` and `reports/error_analysis.md`.

## Deployment

The prototype uses a Gradio application connected to a separate Python prediction backend.

The application accepts eight sensor measurements and automatically calculates four delta features. The saved pipeline performs imputation, scaling and classification.

The application is intended to use model version `v0001`, with a decision threshold of 0.5 stored in the model metadata.

The model loader verifies the model fingerprint before loading. Invalid sensor measurements and missing model versions produce clear backend error messages.

The application is a research demonstration and must not be used for medical diagnosis or occupational safety decisions. Its probability outputs are uncalibrated model scores.

### Installation and execution

The environment is defined in `environment.yml`, with pinned package versions in `requirements.txt`.

To recreate the environment:

```bash
conda env create -f environment.yml
conda activate coldstress
```

To reproduce training and evaluation:

```bash
python -m coldstress.retrain
```

To start the application locally after integration:

```bash
MODEL_VERSION=v0001 python app.py
```

Hugging Face Space URL: Pending final application integration and deployment verification.

### Experiment tracking and reproducibility

The complete training workflow records experiment settings, random seeds, dataset fingerprints and evaluation metrics in `reports/runs.jsonl`.

The first complete tracked workflow generated:

| Experiment stage | Records |
|---|---:|
| Cross-validation | 70 |
| Threshold comparison | 210 |
| Final evaluation | 1 |
| Total | 281 |

The model registry contains versions `v0001` and `v0002`. Previous versions are preserved rather than overwritten.

Each version contains the trained pipeline, metadata and an automatically generated model card.

The local reproducibility run produced identical final evaluation metrics and dataset fingerprints between both model versions.

### Software quality

The backend passed 48 automated tests covering data integrity, grouped splitting, leakage prevention, feature engineering, input validation, model loading, prediction ranges, versioned storage and experiment tracking.

Ruff formatting and linting also passed locally.

Fresh-clone verification and final deployment checks are pending team integration.

A future sponsor deployment would require a reliable sensor data collection pipeline, external validation and clearly defined procedures for handling false alarms and missing measurements.

## Technical risks that remain

| Risk | Evidence | Likelihood | Impact | First three weeks of capstone |
|---|---|---|---|---|
| Limited participant diversity | Only 14 individuals | High | High | Recruit more diverse participants and establish a data collection plan |
| Excessive false alarms | 367 false positives and 13.03% test precision | High | High | Investigate additional predictive signals and collect independent validation data |
| Missing sensor measurements | Approximately 30% missing five-minute heart rate | High | Medium | Improve sensor reliability and evaluate missing-data strategies |
| Limited environmental relevance | Data collected in relatively mild conditions | High | High | Obtain data from realistic cold working environments |
| Subjective target labels | Thermal sensation votes are not medical measurements | High | High | Define appropriate outcomes with domain specialists |
| Unverified transfer to new populations | Only three held-out participants | High | High | Establish a larger independent participant-level test dataset |

## Plan for the capstone

The first priority should be improving the available data rather than increasing model complexity.

During the capstone, we recommend collecting wearable sensor measurements from a larger and more diverse group of participants under realistic cold conditions. Sensor reliability and the timing of measurements should be documented carefully.

We also recommend consulting domain specialists to determine whether subjective thermal sensation is an appropriate outcome for the intended application or whether additional physiological measurements are needed.

Logistic Regression should remain an initial baseline because it performed competitively with the more complex approaches and was easier to explain and deploy.

A new independent participant-level test dataset should be collected before further model development is assessed.

The feasibility verdict could change if future experiments demonstrate that the model consistently exceeds simple baselines and achieves the required precision and recall on a larger, independent group of participants.

Until then, the prototype should remain a research demonstration.

## Team and sources

### Team contributions

| Member | Responsibilities |
|---|---|
| Devashree Paranjape | Project scope, dataset investigation, original data documentation, initial project structure, data preparation and feature engineering |
| Arif Elshafea | Data pipeline improvements, feature comparison, model training, threshold tuning, evaluation, error analysis, experiment tracking, model registry, prediction backend, automated testing and technical documentation |
| Sara Aly | Gradio application and deployment |

### Sources

1. Liu, S., Schiavon, S., Das, H. P., Jin, M., and Spanos, C. J. (2019). *Personal thermal comfort models with wearable sensors*. Building and Environment.
2. Mendeley Data. https://doi.org/10.17632/6r9xpkxgjr.1
3. AIGC 5005 course materials and Final Project instructions.
4. Scikit-learn documentation. https://scikit-learn.org/
5. PyTorch documentation. https://pytorch.org/docs/
6. Gradio documentation. https://www.gradio.app/docs
7. OpenAI ChatGPT. Used to assist with software implementation, debugging, interpretation of experimental results and documentation.