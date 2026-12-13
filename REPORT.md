# Early Cold-Stress Detection from Wearable Sensors: Technical Report

**Course:** AIGC 5005 — AI Capstone Project Preparation  
**Institution:** Humber Polytechnic  
**Team:** Arif Elshafea, Devashree Paranjape and Sara Aly

## Summary

**Verdict: Not feasible as stated.**

The selected logistic regression model reached a mean validation recall of 0.633 but a precision of only 0.146, against the targets of recall ≥ 0.50 and precision ≥ 0.25 set in SCOPE.md. Its mean validation F1 of 0.229 beat the simple ankle-temperature rule (0.208) by only 0.02, which is less than the fold-to-fold spread of about 0.06. On the three unseen test participants it found 55 of 70 cold observations but raised 367 false alarms (precision 0.130, recall 0.786), and its F1 (0.2236) was lower than the ankle-temperature rule's (0.2828). More participants, better sensor data and validation under realistic cold conditions would have to change before this could be reconsidered.

## Problem and capstone link

Outdoor workers may experience cold conditions for extended periods. A wearable sensor system could help workers and safety supervisors identify cold discomfort and consider preventive actions, such as adding clothing layers or taking a warm break.

Our research question is:

**Can wearable sensor data predict cold sensation in unseen individuals?**

Missed cold observations could delay preventive actions, while frequent false alarms could reduce user confidence.

This prototype investigates technical feasibility. It predicts subjective cold sensation, not hypothermia or clinically measured cold stress.

## Data availability and quality

The dataset was downloaded from Mendeley Data and was published by Liu et al. (2019) under the CC BY 4.0 licence.

| Dataset characteristic | Value |
|---|---:|
| Original observations | 3,843 |
| Original columns | 82 |
| Participants | 14 |
| Removed observations | 83 |
| Cleaned observations | 3,760 |
| Cold observations | 311 (8.3%) |

Each observation represents a thermal sensation vote with sensor and environmental measurements collected before the vote. The binary target is defined as `cold = 1` when `therm_sens <= -1.0`, and 0 otherwise.

### Data quality

| Sensor | 5-minute missing | 60-minute missing |
|---|---:|---:|
| Heart rate | 30.13% | 24.09% |
| Wrist temperature | 7.95% | 7.67% |
| Ankle temperature | 4.45% | 4.20% |
| Lower-leg air temperature | 8.41% | 8.16% |

These percentages were calculated using development data only.

Observations with missing targets or all core body measurements missing are removed. Remaining missing features are handled using median imputation.

The original dataset is excluded from GitHub. Its SHA-256 fingerprint is verified automatically and recorded in experiment logs and model metadata.

### Bias, privacy and limitations

The observations represent repeated measurements from only 14 individuals, not 3,760 independent participants. The data was collected under relatively mild environmental conditions rather than extreme cold working conditions.

Thermal sensation is subjective, and direct medical measurements of cold stress were unavailable. Participants are represented by numbered identifiers. No sponsor-owned data or confidential documents are included.

Further dataset details are provided in `DATA.md`.

## Approach and why

### Data splitting

Person-grouped splitting prevents observations from the same individual appearing in both training and evaluation data.

| Dataset | Participants | Observations | Cold cases |
|---|---:|---:|---:|
| Development | 11 | 2,831 | 241 |
| Held-out test | 3 | 929 | 70 |

Five-fold stratified grouped cross-validation was performed using seed 42. Every fold contained both classes, with no participant overlap.

The held-out participants were evaluated only after model, feature and threshold selection.

The three held-out participants were scored 3 times with the same frozen model and threshold (the saved versions v0001 and v0002, plus one fresh-clone verification run that created v0003), to check reproducibility. The results were identical, and no model, feature or threshold decision was based on them.  

### Features and leakage prevention

Two feature sets were compared:

- Full: 68 features, including sensor measurements, environmental measurements and four delta features.
- Compact: 12 features, consisting of eight sensor measurements and four delta features.

The compact set uses five-minute and sixty-minute averages of heart rate, wrist temperature, ankle temperature and lower-leg air temperature. Delta features are calculated as the five-minute mean minus the sixty-minute mean.

Participant identifiers, target-related survey responses, fixed personal characteristics and excessively sparse features were excluded. The compact set also excludes environmental measurements, activity features and additional sensor statistics to simplify deployment.

Detailed exclusion reasons are documented in `DATA.md`.

Imputation and scaling were fitted only on training observations within each fold. The final fitted preprocessing is saved with the classifier.

### Models and framework selection

| Approach | Reason |
|---|---|
| Logistic Regression | Simple, interpretable classical model |
| Random Forest | Tests nonlinear relationships |
| PyTorch neural network | Tests whether deep learning improves performance |

The classical models used scikit-learn with balanced class weights. The PyTorch model used two hidden layers of 32 and 16 neurons and weighted binary cross-entropy.

Three Logistic Regression regularization settings and two Random Forest depths were compared using identical validation folds.

Logistic Regression with C=0.1, the compact feature set and threshold 0.5 was selected before held-out evaluation. Its performance was close to the leading candidates relative to their variation across folds, while requiring fewer sensor inputs and achieving higher recall.

The models were not tuned equally. Logistic regression and the forest were each tried with two or three settings, the PyTorch network with one setting (50 epochs), and only logistic regression had its decision threshold tuned. With all 68 features, the models' mean AUC scores were close (0.685 to 0.700), and the spread across folds (about 0.04 to 0.10) was larger than the gaps between models, so this comparison does not show that the network cannot do better. For the capstone we will tune all models the same way and use one threshold rule for each.

## Baseline and final results

### Success criteria

F1-score was selected as the primary metric because cold observations represent only 8.3% of the dataset. Accuracy alone would be misleading.

The predefined success criteria were:

- Exceed both baselines on mean F1.
- Achieve at least 50% mean validation recall.
- Achieve at least 25% mean validation precision.

In validation, the selected model exceeded both baselines on mean F1 but did not satisfy the precision requirement. On the held-out participants it did not beat the ankle-temperature rule.

### Cross-validation results

Representative configurations at threshold 0.5:

| Approach | Features | Mean F1 | F1 SD | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Majority baseline | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Temperature baseline | 1 | 0.2078 | 0.0554 | 0.1804 | 0.3096 |
| Logistic Regression, C=10 | 68 | 0.2368 | 0.0616 | 0.1586 | 0.5831 |
| Logistic Regression, C=0.1 | 68 | 0.2366 | 0.0580 | 0.1564 | 0.5961 |
| Random Forest, depth=5 | 68 | 0.2176 | 0.0835 | 0.1774 | 0.3840 |
| PyTorch | 68 | 0.1979 | 0.0555 | 0.2030 | 0.2641 |
| Selected Logistic Regression, C=0.1 | 12 | 0.2294 | 0.0617 | 0.1462 | 0.6330 |

The majority baseline always predicts not cold. The temperature baseline predicts cold when five-minute ankle temperature is below 28°C; missing ankle measurements produce a not-cold prediction.

The selected model's improvement over the temperature baseline was small relative to the variation across folds. Its validation F1 ranged from 0.1575 to 0.3077.

Complete results are saved in `reports/results.csv` and `reports/cv_results.csv`.

### Decision threshold comparison

Seven thresholds from 0.3 to 0.9 were evaluated for Logistic Regression using development data only.

| Configuration | Threshold | Mean F1 | Precision | Recall |
|---|---:|---:|---:|---:|
| Full, C=0.1 | 0.6 | 0.2426 | 0.1860 | 0.4402 |
| Full, C=10 | 0.5 | 0.2368 | 0.1586 | 0.5831 |
| Compact, C=0.1 | 0.5 | 0.2294 | 0.1462 | 0.6330 |

No tested configuration achieved both precision and recall targets. The compact model with threshold 0.5 was retained because of its higher recall and simpler inputs.

The validation scores reported for the selected model are slightly optimistic, because the model, feature set and threshold were chosen as the best of several options on the same five folds. The held-out test is the fairer estimate, and it was lower (F1 0.224 on test against 0.229 in validation, with precision 0.130 against 0.146).

Detailed results are saved in `reports/threshold_results.csv`.

### Final held-out evaluation

| Metric | Result |
|---|---:|
| Accuracy | 0.5888 |
| Precision | 0.1303 |
| Recall | 0.7857 |
| F1-score | 0.2236 |
| ROC-AUC | 0.7551 |
| Average precision | 0.1739 |

**Confusion matrix**

| Actual / Predicted | Not cold | Cold |
|---|---:|---:|
| Not cold | 492 (TN) | 367 (FP) |
| Cold | 15 (FN) | 55 (TP) |

The model detected 55 of 70 actual cold observations. However, only approximately 13% of its cold predictions were correct.

The high false-alarm rate supports the verdict of not feasible as stated. No model settings or thresholds were changed based on held-out performance.

On the same three held-out participants, the simple ankle-temperature rule reached an F1 of 0.2828, higher than the selected model's 0.2236. With only three participants and 70 cold observations this is a noisy comparison, but it is consistent with the validation result, where the model's advantage over the rule (0.02) was smaller than the fold-to-fold spread. The selected model therefore did not beat the simple baseline on unseen people, which meets the "not feasible as stated" condition in SCOPE.md.

### Per-participant evaluation

| Participant | Rows | Cold cases | Precision | Recall | F1 | FP |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 322 | 25 | 0.1919 | 0.7600 | 0.3065 | 80 |
| 5 | 229 | 40 | 0.2636 | 0.8500 | 0.4024 | 95 |
| 7 | 378 | 5 | 0.0103 | 0.4000 | 0.0201 | 192 |

Participant 5 met both numerical precision and recall targets individually. Participant 7 accounted for approximately 52.3% of all false positives.

This variation highlights the difficulty of generalizing across individuals. Differences in class prevalence, sensor measurements and subjective thermal perception may contribute.

Results are saved in `reports/per_participant.csv`.

### Error analysis

The ten worst predictions were selected using the absolute difference between actual labels and predicted cold scores.

**Finding 1 — Low skin temperature:** All ten were false positives, with model scores between 80.79% and 92.37%. Nine had five-minute ankle temperatures below 28°C, suggesting that low skin temperature does not always reflect perceived cold sensation.

**Finding 2 — Missing measurements:** Seven of the ten observations contained two to five missing features. Missing measurements and median imputation may contribute to errors. However, three observations contained complete features.

These findings describe observed patterns, not proven causes.

Evidence is saved in `reports/worst_predictions.csv` and `reports/error_analysis.md`.

## Deployment

The Gradio application is designed to accept eight sensor measurements and calculate four delta features automatically. The intended deployment version is `v0001`, with a saved threshold of 0.5.

The backend validates inputs and checks model integrity. Invalid inputs and missing model versions produce clear error messages. Sensor limits and default model settings are defined in `configs/base.yaml`, and environment variables are documented in `.env.example`.

The prototype is not suitable for medical diagnosis or occupational safety decisions. Its probability outputs are uncalibrated model scores.

### Installation and execution

```bash
conda env create -f environment.yml
conda activate coldstress
```

Reproduce training and evaluation:

```bash
python -m coldstress.retrain
```

Start the application after integration:

```bash
MODEL_VERSION=v0001 python app.py
```

**Hugging Face Space:** Pending final deployment verification.

### Tracking and reproducibility

The complete tracked workflow generated 281 records in `reports/runs.jsonl`: 70 cross-validation evaluations, 210 threshold evaluations and one final evaluation.

Each record includes settings, seed, dataset fingerprint and metrics.

Registry versions `v0001`, `v0002` and `v0003` contain the fitted pipeline, metadata, model fingerprint and automatically generated model card. Both versions produced identical final metrics and dataset fingerprints during local reproducibility testing.

The training command creates new model versions without overwriting previous versions.

### Software quality

All 54 automated tests passed locally, including parametrized tests for data integrity, splitting, leakage prevention, configuration, input validation, model loading and prediction ranges. Ruff formatting and linting also passed.

A local CPU prediction, including initial model loading and integrity verification, completed in 0.5762 seconds, meeting the five-second requirement. Evidence is saved in `reports/prediction_check.txt`.

Fresh-clone verification was completed successfully using a newly created Conda environment. All 54 tests passed, Ruff formatting and linting passed, and the complete training workflow reproduced identical evaluation metrics while creating model version `v0003`. Detailed evidence is saved in `reports/fresh_clone_check.txt`. Final integrated application and deployment checks remain pending.

A sponsor deployment would require reliable sensor collection, external validation and procedures for handling false alarms.

## Technical risks that remain

| Risk | Evidence | Likelihood | Impact | First three weeks of capstone |
|---|---|---|---|---|
| Limited participant diversity | 14 participants | High | High | Recruit more diverse participants |
| Excessive false alarms | 367 false positives | High | High | Investigate additional predictive signals |
| Missing measurements | 30.13% missing five-minute heart rate | High | Medium | Improve sensor reliability |
| Environmental limitations | Mild weather dataset | High | High | Collect realistic cold-environment data |
| Subjective labels | No medical measurements | High | High | Consult domain specialists |
| Limited generalization evidence | Three held-out participants | High | High | Establish a larger independent test dataset |

## Plan for the capstone

The first priority should be improving data availability and quality rather than increasing model complexity.

We recommend collecting wearable measurements from more diverse participants under realistic cold working conditions, improving sensor reliability and consulting domain specialists about appropriate outcome measurements.

Logistic Regression should remain an initial baseline because it performed competitively and was easier to explain and deploy.

Before comparing models again, the neural network should be tuned as carefully as the other models, and every model should use the same rule for choosing its decision threshold. The label should also be reconsidered: a self-reported vote should be replaced or supported by an objective measure of cold stress that suits the capstone setting.

The feasibility verdict could change if future experiments consistently exceed both baselines and achieve at least 25% precision and 50% recall on a larger independent participant-level dataset.

Until then, the prototype should remain a research demonstration.

## Team and sources

### Team contributions

| Member | Responsibilities |
|---|---|
| Devashree Paranjape | Project scope, dataset investigation, original data documentation, initial project structure, data preparation and feature engineering |
| Arif Elshafea | Data pipeline improvements, feature comparison, model training, threshold tuning, evaluation, error analysis, tracking, registry, prediction backend, automated testing and technical documentation |
| Sara Aly | Gradio application and deployment |

### Sources

1. Liu, S., Schiavon, S., Das, H. P., Jin, M., and Spanos, C. J. (2019). *Personal thermal comfort models with wearable sensors*. Building and Environment.
2. Mendeley Data. https://doi.org/10.17632/6r9xpkxgjr.1
3. AIGC 5005 course materials and Final Project instructions.
4. Scikit-learn documentation: https://scikit-learn.org/
5. PyTorch documentation: https://pytorch.org/docs/
6. Gradio documentation: https://www.gradio.app/docs
7. OpenAI ChatGPT: used to assist with debugging, testing, interpretation and documentation.
8. Anthropic Claude: used to explain concepts, plan the data preparation and review the wording of documentation. Team members checked all reported numbers against the saved result files.