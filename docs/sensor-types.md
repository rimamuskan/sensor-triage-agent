# Sensor types and the log format

The platform ingests tilde-delimited text logs with one reading per line and a
header row. Five fields are required, in this order:

```
device_id~timestamp~temperature~vibration~humidity
DEV-001~2026-01-01T00:00:00Z~21.52~1.31~53.8
```

`device_id` is a free-form identifier such as `DEV-001`. `timestamp` is ISO 8601
and may carry a `Z` or an offset; it is stored as naive UTC. The three sensor
fields are floats.

## The three metrics

**Temperature** is measured in degrees Celsius and is the metric that drifts
slowest. Plausible values run from -50 to 150. In the generated sample data each
device starts near 21.5 degrees and wanders by a fraction of a degree per
reading, with an injected drift on some devices.

**Vibration** is a dimensionless index on the platform's own scale, not a
physical unit, and runs from 0 to 500. In the sample data it sits near 1.2 and
is the noisiest of the three metrics, so it produces more z-score flags than the
other two.

**Humidity** is relative humidity as a percentage, from 0 to 100. The sample
data sits near 54 percent with a slow downward drift.

Values outside those ranges are not anomalies: they are impossible, and the
validator rejects the whole row rather than flagging the cell. A temperature of
999 and a humidity of 150 both end up in the rejected table, with the reason
recorded.

## Sampling and gaps

The sample generator writes one reading per minute per device, five devices,
one thousand readings each, which is why a device's statistics cover about
sixteen and a half hours. Real deployments drop readings, and a dropped reading
shows up in three places: a missing cell, an imputed cell once the cleaner has
filled it, and a gap between consecutive timestamps that the quality report
measures as `largest_gap_seconds`.

## Why the metric matters to anomaly detection

Each metric is scored separately, per device, because their scales differ by two
orders of magnitude. A single global threshold across all three would flag every
vibration reading and none of the temperatures. The platform therefore keeps
one set of statistics per device per metric, and anomaly scores are always read
against the metric they came from.
