# Data quality: validation, cleaning and the score

Quality is reported separately from anomalies. Anomalies are about the physics;
quality is about whether the numbers can be trusted at all.

## Validation

Every row is checked before it is stored. A row is rejected, with a reason
recorded, when it has the wrong number of fields, an empty device id, an
unparseable timestamp, every sensor cell missing, or a value outside the
physical range for that metric. Rejection is per row, not per cell: one
impossible temperature loses the whole line, because the row is the unit that
arrived and the rest of it cannot be trusted either.

## Cleaning and imputation

Surviving rows are cleaned per device, in time order. A missing cell is filled
by linear interpolation when the gap is at most three consecutive readings;
longer gaps fall back to the rolling mean over the previous five readings. Every
filled cell is recorded in `imputed_flags` with the metric it belongs to, which
is what lets the anomaly stage exclude it and the report count it.

## The score

The report gives each device a score from 0 to 100:

```
score = 100 - (0.35*missing_pct + 0.25*imputed_pct + 0.20*outlier_pct
               + 0.10*duplicate_pct + 0.10*reject_pct)
```

The weights encode a judgement: missing data hurts most, then values that had to
be invented, then outliers, then duplicate and rejected lines. Duplicates are
not counted twice in the reject share. The result is clamped to 0 to 100, and
the overall score is the same formula over the whole job.

A score near 99 means the data is usable and a small share of cells were
repaired. It says nothing about whether the readings are physically sensible,
which is what the anomaly report is for.

## Reading a report next to anomalies

The two reports are meant to be read together. A device with a low quality score
and few anomalies usually means the sensor is dropping or corrupting readings. A
device with a high quality score and many anomalies is reporting faithfully
about something going wrong in the real world. Confusing those two is the most
common way to misread this platform.
