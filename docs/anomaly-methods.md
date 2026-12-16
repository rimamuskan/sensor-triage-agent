# Anomaly methods: IQR, z-score and spike

Three checks run per device and per metric over cleaned data. A cell can be
flagged by more than one method, and the report keeps every flag rather than
deduplicating, so the methods can be compared.

All three run on **observed values only**. Imputed cells are excluded, because a
value the cleaner invented must never be reported as an outlier. A device with
fewer than ten readings is skipped entirely, and so is a metric with fewer than
ten observed values, since no method is meaningful on a tiny sample.

## Z-score

The z-score measures how many standard deviations a value sits from the mean of
its own device and metric:

```
z = (x - mean) / std          flag when |z| > 3.0
```

The standard deviation is the population one (`ddof=0`), and the score stored
with the flag is `|z|`. It is the cheapest method and the most familiar one, but
it assumes roughly symmetric data: a long tail inflates the standard deviation
and hides real outliers, and a tight cluster makes trivial deviations look
extreme. If the standard deviation is zero the check is skipped rather than
dividing by zero.

## IQR

The interquartile range method uses quantiles, so a few extreme values cannot
inflate the scale the way they inflate a standard deviation:

```
IQR = Q3 - Q1
flag when x < Q1 - 1.5*IQR  or  x > Q3 + 1.5*IQR
```

The fences at 1.5 times the IQR are Tukey's, the same rule a box plot draws its
whiskers at. The stored score is how far outside the fence the value sits, in
units of IQR. If the spread is zero the check is skipped. On the sample data IQR
flags far more cells than z-score, because the vibration distribution is skewed
and the quartiles stay tight.

## Spike

The spike check looks for a sudden jump away from recent history rather than
away from the whole series:

```
reference = median of the previous 7 readings   (min 3 available)
score     = |x - reference| / device_std
flag when score > 4.0
```

The minimum in the first line is not a setting of its own. The platform derives
it from the window as `max(2, window // 2)`, so the reference median needs three
previous readings at the default window of 7, and six at a window of 12. The
formula is written out here rather than only its result, because a bare number
goes stale as soon as the window changes.

Two further choices in that formula are deliberate. The reference window is the
readings **before** the current one, because a value inside its own window drags
the window's statistics toward itself and the check could never fire. The scale
is the device's own standard deviation for that metric, not the window's,
because a rolling standard deviation over seven near-identical readings is
unstable and dividing a small jump by a near-zero scale produced a flood of
false flags: 121 temperature flags for 27 real spikes, against 29 flags once the
series scale was used.

The rolling median still adapts to drift, so a slowly moving sensor is not
reported as a spike while a sudden jump is.

## What none of the methods catch

A sustained level shift looks normal to all three once the window has moved
past it. Seasonality is invisible because no method models a daily or weekly
cycle. Correlated failures, where temperature and vibration move together
because a bearing is failing, are missed because each metric is scored alone.
Those are the reasons the platform reports quality separately from anomalies: a
sensor that has drifted for a week has good data quality and bad physics.
