# SCOPE: Early cold-stress detection from wearable sensors

| Heading | Decision |
|---|---|
| **Team** | Devashree Paranjape (@pardevashree), Arif Elshafea (@arifelshafea), Sara Aly (@SaraAly2026). Own problem, to be pitched to sponsors working on cold-weather safety for outdoor workers. |
| **Problem and user** | People who work outdoors in cold weather often do not notice early cooling, because heavy clothing hides it. A safety officer or the wearer today relies only on what the person says they feel. We test whether wearable signals (skin temperature at wrist and ankle, heart rate, temperature near the body) and weather can flag a clear "feeling cool" state without asking the person. |
| **Decision it supports** | Warn the wearer or supervisor to add layers or take a warm break. A missed cold case costs more (the person stays cold longer) than a false alarm (an unneeded warm-up). |
| **Task and target** | Binary classification. `cold = 1` when the person's own vote `therm_sens` is -1 ("slightly cool") or colder on the -3 to +3 scale; otherwise 0. The label is a self-reported survey vote, not a medical measure of hypothermia. |
| **Data** | Liu et al. (2019), *Personal thermal comfort models with wearable sensors*, Mendeley Data, DOI 10.17632/6r9xpkxgjr.1, CC BY 4.0. 3,843 rows and 82 columns, 14 people, 2 to 4 weeks each (Oct 2016 to Jun 2017). Each row is one survey vote with sensor and weather summaries (mean, slope, spread) for the 5, 15 and 60 minutes before the vote. A script loads it (`coldstress/data.py`). Survey answers (`therm_pref`, `location`) and fixed per-person facts (sex, age, height, weight, questionnaire scores) are excluded because they are not sensor data at prediction time and let the model recognise people. Proof of opening: see the rows below the table. No personal identifiers (people are numbered 1 to 14). |
| **Success** | Measure: F1 on the cold class, with recall and precision, on people the model has never seen (grouped folds, then 3 held-out people tested once). Baselines to beat: (1) always "not cold" (F1 = 0); (2) a simple rule, "cold if 5-minute ankle skin temperature is below 28 °C" (threshold taken from Liu et al., not tuned by us). **Worth continuing** if the chosen model beats both baselines on F1 and reaches recall of at least 0.5 at precision of at least 0.25 on average across validation folds (cold is about 8% of rows, so 0.25 precision is about three times chance). **Not feasible as stated** if no model beats the ankle rule on F1 for unseen people. |
| **Deployment** | Public Hugging Face Space (data is public). Gradio page: enter sensor values, get "cold" or "not cold" with a clear message for bad input. |
| **Risks** | 1. The label is a personal feeling and people vote differently. Fallback: report per-person results and the person-level spread. 2. Only 14 people and about 8% cold rows (some people have 1 to 5 cold rows). Fallback: grouped folds with stratification, report the spread, state the limit plainly. 3. Weak signal: cold and non-cold rows overlap in skin temperature, and 83 rows had no body signal. Fallback: report "not feasible as stated" with the evidence. 4. Data is from mild weather (10 to 16 °C), not extreme cold. Fallback: state it as a limit and list what real cold-weather data would be needed. |
| **Out of scope** | True hypothermia detection, predicting ahead in time, raw minute-by-minute data, per-person calibration, extreme-cold data. |
| **Capstone link** | A candidate foundation for a sponsor project on cold-weather safety for outdoor workers. |

Proof of opening `raw_data_Liu.csv`: 3,843 rows × 82 columns. First 3 rows, 8 of 82 columns shown (NaN = missing in the source file):

```
Shape: (3843, 82)
   ID           Vote_time  therm_sens  mean.hr_5  mean.WristT_5  mean.AnkleT_5  mean.PantT_5  mean.Temperature_60
0   3 2017-05-01 10:10:00         0.0        NaN           32.7           30.6          22.7                 21.2
1   3 2017-05-01 10:35:00         0.6        NaN           32.9           31.2          25.3                 23.1
2   3 2017-05-01 11:40:00        -0.1        NaN           34.5           30.1          25.6                 24.8
```
