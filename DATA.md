# DATA card

## Source and licence
- Liu, S., Schiavon, S., Das, H. P., Jin, M., Spanos, C. J. (2019). *Personal thermal comfort models with wearable sensors*. Building and Environment. Data: Mendeley Data, DOI 10.17632/6r9xpkxgjr.1, file `raw_data_Liu.csv`. Licence: CC BY 4.0.
- How to get it: download from the DOI above and save as `data/raw/raw_data_Liu.csv`. `coldstress/data.py` stops with a clear message if the file is missing or its fingerprint does not match. The raw file is not committed (see `.gitignore`).
- Fingerprint (SHA-256 of the file we trained on): `5cf458abe9bcf3dc607f8807f8e2502bcdde69c78a4affa9fbbca238233471c2` (computed by file_hash() in data.py; every training run logs it).
- The expected fingerprint is stored in `configs/base.yaml` and automatically verified before loading the dataset.

## Size
- Raw file: 3,843 rows, 82 columns, 14 people (IDs 1 to 14), 152 to 399 votes each, Oct 2016 to Jun 2017. The paper reports 3,848 votes; our file has 5 fewer, and per-person counts differ by a few rows (for example IDs 2, 4, 5, 9). We use the file as published.
- After cleaning: 3,760 rows (83 removed). Cold rows: 311 (8.3%).
- Split: 3 held-out test people (IDs 3, 5, 7), 929 rows, 70 cold. Development: 11 people, 2,831 rows, 241 cold, used with 5 person-grouped folds. 3 test people are chosen once with seed 42, requiring at least 60 cold rows in the test set (min_test_cold_rows). The other 11 people are used with 5 folds (StratifiedGroupKFold, seed 42) that keep each person in one fold and spread cold rows across folds. Fold validation cold counts: 48, 29, 38, 38, 88. The test rows are used only for final evaluation of the previously selected model. Subsequent reproducibility runs repeat the same fixed evaluation without changing the model or threshold based on test performance.

## What a row is
One survey vote taken by a person in daily life, with sensor and weather summaries for the 5, 15 and 60 minutes (weather: 60 and 480 minutes) **before** the vote. Each signal has `mean.`, `grad.` (slope) and `sd.` columns. The `_5` window is the 5 minutes just before the vote. It is not a resting period.
- Body signals: heart rate (`hr`), wrist skin temperature (`WristT`), ankle skin temperature (`AnkleT`), air temperature near the lower leg (`PantT`), wrist activity (`act`).
- Weather from a nearby station: temperature, humidity, wind speed, solar radiation.

## Label
- Target source: `therm_sens`, the person's own vote on the ASHRAE scale, -3 (cold) to +3 (hot), with decimals.
- `cold = 1` if `therm_sens <= -1.0` ("slightly cool" or colder), else 0. Threshold is `cold_threshold` in `configs/base.yaml`.
- Who decided: each person, at the moment of the vote. It is a feeling, not a medical measurement of hypothermia, and people differ in how they vote (person 6: 75 cold rows, 31% of their votes; person 8: 1 cold row, 0.3%).
- Why -1: -1.5 or colder gives only 97 rows; below 0 includes people who are almost neutral, where sensors barely differ (average ankle temperature differs by only 0.5 °C between votes of -0.2 and +0.2, against a spread of about 2.5 °C).

## Columns left out, and why
| Column(s) | Reason |
|---|---|
| `therm_pref` | Survey answer given with the target vote, not known at prediction time (leakage) |
| `location` | Survey answer (indoor or outdoor) given at vote time, not a sensor |
| `Sex, Age, Height, Weight, ColdSens, ColdExp, Workhr, Coffeeintake` | Fixed per person. With only 14 people they let a model recognise the person instead of learning from sensors, and they are not sensor data |
| `ID`, `Vote_time` | Used only for the person-grouped split and for ordering, never as features |
| `therm_sens` | Is the target |
| `cold` | Derived binary target, excluded from model inputs |
| `mean.act_5, grad.act_5, sd.act_5, grad.act_15, sd.act_15` | More than 50% missing (56% to 86%) |

Full candidate feature set: 64 original columns + 4 delta columns = 68. Delta = `mean.<signal>_5 - mean.<signal>_60` for heart rate, wrist, ankle and leg-air temperature. It uses only the same row, so no personal calibration and no leakage across people.

The final model uses a compact set of 12 features, as explained in the Final feature selection section below.

## Missing values and quality
- Missing sensor values were counted on the development rows only (the 11 development participants, not the held-out test people). At the 5-minute window: heart rate 30.13%, wrist temperature 7.95%, ankle temperature 4.45%, lower-leg air temperature 8.41%. At the 60-minute window: heart rate 24.09%, wrist 7.67%, ankle 4.20%, lower-leg air 8.16%. Most gaps come from sensor loss.
- 83 rows had all four core body signals missing and were removed (the sensor exclusion rule uses no label information).
- Rows with missing target values are removed before creating the binary target.
- Remaining gaps are filled with the **median**, fitted on training rows only (skin temperature is skewed: wrist skew -1.7).
- No fully duplicated rows. 33 person-and-minute pairs have two **different** votes (kept, since they are different votes). The paper also flags person 4's answers as questionable.
- Outliers are kept: wrist temperature 16 to 38 °C and heart rate 50 to 168 bpm are possible values, and very cold skin is the signal we look for.

## Bias, privacy and limits
- 14 adults (6 female, 8 male), mostly young, in Berkeley and San Francisco, in mild weather (outdoor about 10 to 16 °C). Not extreme cold, not a work setting with heavy clothing.
- No direct personal identifiers: people are numbered 1 to 14.
- What we could not get: minute-by-minute raw signals (published separately, not used here), and any direct hypothermia measurement.

## Confidentiality statement
This repository uses only the public dataset above. It contains no sponsor data, credentials or internal documents.

## Final feature selection

Two feature sets were compared using five-fold person-grouped cross-validation.

| Feature set | Original features | Engineered features | Total |
|---|---:|---:|---:|
| Full | 64 | 4 | 68 |
| Compact | 8 | 4 | 12 |

The compact feature set was selected for the final model.

### Selected features

| Feature | Description |
|---|---|
| `mean.hr_5` | Five-minute mean heart rate |
| `mean.WristT_5` | Five-minute mean wrist skin temperature |
| `mean.AnkleT_5` | Five-minute mean ankle skin temperature |
| `mean.PantT_5` | Five-minute mean air temperature near the lower leg |
| `mean.hr_60` | Sixty-minute mean heart rate |
| `mean.WristT_60` | Sixty-minute mean wrist skin temperature |
| `mean.AnkleT_60` | Sixty-minute mean ankle skin temperature |
| `mean.PantT_60` | Sixty-minute mean air temperature near the lower leg |
| `delta.hr` | Heart rate difference |
| `delta.WristT` | Wrist temperature difference |
| `delta.AnkleT` | Ankle temperature difference |
| `delta.PantT` | Lower-leg air temperature difference |

Each delta feature is calculated by subtracting the 60-minute mean from the 5-minute mean.

The eight original sensor measurements are entered into the application, and the four delta features are calculated automatically.

The compact feature list is stored in `configs/base.yaml` and recorded in the saved model metadata.

### Additional feature exclusions

The compact model excludes 56 features from the full 68-feature candidate set.

| Excluded feature group | Count | Reason |
|---|---:|---|
| Environmental measurements | 24 | Reduce dependence on external weather measurements |
| Body sensor gradients and standard deviations | 24 | Simplify data collection and application inputs |
| Fifteen-minute body sensor means | 4 | Reduce the number of measurement windows |
| Physical activity features | 4 | Reduce input complexity |
| **Total** | **56** | |

### Development data missing values

The following missing-value percentages were calculated using development data only.

| Sensor measurement | Five-minute missing values | Sixty-minute missing values |
|---|---:|---:|
| Heart rate | 30.13% | 24.09% |
| Wrist skin temperature | 7.95% | 7.67% |
| Ankle skin temperature | 4.45% | 4.20% |
| Air temperature near the lower leg | 8.41% | 8.16% |

Heart rate contains considerably more missing measurements than the temperature sensors.

These percentages refer specifically to development data and therefore differ from the original dataset-wide estimates.

### Justification for feature selection

Representative Logistic Regression configurations at a decision threshold of 0.5:

| Configuration | Features | Mean F1 | F1 SD | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Full, C=10 | 68 | 0.2368 | 0.0616 | 0.1586 | 0.5831 |
| Compact, C=0.1 | 12 | 0.2294 | 0.0617 | 0.1462 | 0.6330 |

The compact model achieved similar mean F1 relative to the variation across folds and higher recall. It also requires fewer sensor inputs, making the application simpler to use.

Logistic Regression with C=0.1, the compact feature set and a decision threshold of 0.5 was selected before held-out evaluation.

Complete comparison results are available in `reports/results.csv`, `reports/cv_results.csv` and `reports/threshold_results.csv`.

## Data integrity and leakage prevention

The data pipeline was improved to clean missing target values before creating the binary label.

Automatic SHA-256 fingerprint verification was added to the data loader. A missing or modified dataset produces a clear error message before training.

The following checks were completed:

- Original dataset fingerprint verified successfully.
- Incorrect fingerprint rejected.
- Missing dataset handled with a clear error.
- No participant overlap between development and held-out test data.
- No participant overlap between training and validation folds.
- Both target classes present in every cross-validation fold.
- Median imputation and feature scaling fitted on training data only.
- Feature, model and threshold selection performed using development data only.

### Cross-validation verification

| Fold | Training cold rows | Validation cold rows | Validation not-cold rows | Participant overlap |
|---|---:|---:|---:|---:|
| 1 | 193 | 48 | 660 | 0 |
| 2 | 212 | 29 | 574 | 0 |
| 3 | 203 | 38 | 284 | 0 |
| 4 | 203 | 38 | 481 | 0 |
| 5 | 153 | 88 | 591 | 0 |

The fitted preprocessing and classifier are saved together in the versioned model pipeline.

The selected features, model settings, dataset fingerprint and decision threshold are recorded in the model metadata.

The automated backend test suite includes tests for data cleaning, dataset integrity, grouped splitting, leakage prevention and training-only imputation.

## Additional limitations identified during model development

The dataset contains repeated observations from only 14 individuals. Therefore, 3,760 observations do not represent 3,760 independent participants.

The selected model achieved the following results:

| Metric | Mean validation | Held-out test |
|---|---:|---:|
| Precision | 0.1462 | 0.1303 |
| Recall | 0.6330 | 0.7857 |
| F1 | 0.2294 | 0.2236 |

Although the model detects many cold observations, the predefined precision requirement of 0.25 was not achieved.

The error analysis found that all ten worst predictions were false positives. Seven contained missing features, and nine had five-minute ankle temperatures below 28 °C.

These findings suggest that missing measurements and differences between skin temperature and subjective thermal sensation may contribute to prediction errors. They do not establish causation.

The current evidence does not support reliable real-world deployment.

Additional data from a larger and more diverse population in realistic cold working environments, improved sensor quality and external validation would be required.

The prototype is intended for research and feasibility demonstration only. It is not suitable for medical diagnosis or occupational safety decisions.

## Contributions and AI assistance

- Original data exploration, dataset documentation and initial data preparation: Devashree.
- Data integrity improvements, feature comparison, leakage verification and additional findings: Arif.
- OpenAI ChatGPT was used to assist with implementation, testing and documentation.