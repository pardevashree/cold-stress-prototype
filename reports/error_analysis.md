# Error Analysis

The ten worst predictions were selected from the held-out test set using the absolute difference between the actual binary label and the predicted cold probability.

## Finding 1: Low skin temperature and false positives

All ten worst predictions were false positives, with predicted cold probabilities ranging from 80.79% to 92.37%. Nine of these observations had a five-minute ankle temperature below 28°C, although their actual labels were not cold.

This suggests that low skin temperature does not always reflect an individual's perceived thermal sensation. Individual differences in thermal perception may contribute to these errors.

## Finding 2: Missing sensor measurements

Seven of the ten worst predictions contained between two and five missing features. Missing sensor measurements and median imputation may reduce the model's ability to distinguish cold from not-cold observations.

However, three incorrect predictions had no missing features. Therefore, missing data alone cannot explain all the errors.

## Conclusion

The model detects many cold observations but produces too many false alarms. Future work should include more participants, improved sensor data quality and further investigation of individual differences in thermal sensation.

These findings describe observed patterns and possible explanations, not confirmed causal relationships.

The held-out test results were not used to modify the selected model or decision threshold.