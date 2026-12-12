# DATA card

## Source and licence
- Liu, S., Schiavon, S., Das, H. P., Jin, M., Spanos, C. J. (2019). *Personal thermal comfort models with wearable sensors*. Building and Environment. Data: Mendeley Data, DOI 10.17632/6r9xpkxgjr.1, file `raw_data_Liu.csv`. Licence: CC BY 4.0.
- How to get it: download from the DOI above and save as `data/raw/raw_data_Liu.csv`. `coldstress/data.py` stops with a clear message if the file is missing. The raw file is not committed (see `.gitignore`).
- Fingerprint (SHA-256 of the file we trained on): `5cf458abe9bcf3dc607f8807f8e2502bcdde69c78a4affa9fbbca238233471c2` (computed by file_hash() in data.py; every training run logs it).

## Size
- Raw file: 3,843 rows, 82 columns, 14 people (IDs 1 to 14), 152 to 399 votes each, Oct 2016 to Jun 2017. The paper reports 3,848 votes; our file has 5 fewer, and per-person counts differ by a few rows (for example IDs 2, 4, 5, 9). We use the file as published.
- After cleaning: 3,760 rows (83 removed). Cold rows: 311 (8.3%).
- Split: 3 held-out test people (IDs 3, 5, 7), 929 rows, 70 cold. Development: 11 people, 2,831 rows, 241 cold, used with 5 person-grouped folds. 3 test people are chosen once with seed 42, requiring at least 60 cold rows in the test set (min_test_cold_rows). The other 11 people are used with 5 folds (StratifiedGroupKFold, seed 42) that keep each person in one fold and spread cold rows across folds. Fold validation cold counts: 48, 29, 38, 38, 88. The test rows are used once, at the end, for the chosen model only.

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
| `mean.act_5, grad.act_5, sd.act_5, grad.act_15, sd.act_15` | More than 50% missing (56% to 86%) |

Features used: 64 original columns + 4 delta columns = 68. Delta = `mean.<signal>_5 - mean.<signal>_60` for heart rate, wrist, ankle and leg-air temperature. It uses only the same row, so no personal calibration and no leakage across people.

## Missing values and quality
- About 13% of feature values are missing (heart rate 29% at 5 min; wrist 8.5%; ankle 5.6%; leg air 11.4%; weather 6.8%), mostly from sensor loss.
- 83 rows had all four core body signals missing and were removed (rule uses no label information).
- Remaining gaps are filled with the **median**, fitted on training rows only (skin temperature is skewed: wrist skew -1.7).
- No fully duplicated rows. 33 person-and-minute pairs have two **different** votes (kept, since they are different votes). The paper also flags person 4's answers as questionable.
- Outliers are kept: wrist temperature 16 to 38 °C and heart rate 50 to 168 bpm are possible values, and very cold skin is the signal we look for.

## Bias, privacy and limits
- 14 adults (6 female, 8 male), mostly young, in Berkeley and San Francisco, in mild weather (outdoor about 10 to 16 °C). Not extreme cold, not a work setting with heavy clothing.
- No personal identifiers: people are numbered 1 to 14.
- What we could not get: minute-by-minute raw signals (published separately, not used here), and any direct hypothermia measurement.

## Confidentiality statement
This repository uses only the public dataset above. It contains no sponsor data, credentials or internal documents.
