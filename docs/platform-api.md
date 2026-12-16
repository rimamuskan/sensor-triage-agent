# Platform API

The service exposes eight endpoints, all unauthenticated today, all documented
at `/docs` with a machine-readable schema at `/openapi.json`.

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/upload` | accept a `.txt` file, create a job, process it in the background |
| GET | `/jobs/{job_id}` | status and row counts for one job |
| GET | `/jobs` | paginated job list, newest first |
| GET | `/devices` | devices with reading counts and time span |
| GET | `/devices/{device_id}/stats` | descriptive statistics per metric, optional window |
| GET | `/anomalies` | paginated anomalies, filterable by device, metric and window |
| GET | `/quality-report` | per-device quality metrics and a 0 to 100 score |
| GET | `/health` | liveness plus a database round trip |

## Filters and pagination

`/anomalies` takes `device_id`, `metric`, `from`, `to`, `page` and `page_size`.
The window bounds are ISO 8601 and inclusive. An unknown metric name returns 422
with the list of valid names. Pagination is 1-based and capped at 200 rows.

`/devices/{device_id}/stats` takes the same `from` and `to` window and returns
count, mean, min, max, standard deviation, median and the 95th percentile for
each metric, plus the reading count and the latest reading timestamp.

`/quality-report` takes an optional `job_id` and defaults to the newest completed
job. It returns 404 when no job exists, and 409 when the named job exists but has
not finished, because a quality report needs completed rows.

## Response shapes

A paginated list carries `total`, `page`, `page_size` and `items`. An anomaly row
carries `id`, `job_id`, `device_id`, `timestamp`, `metric`, `value`, `method` and
`score`. A quality report carries the job's row counts, the imputed cell count,
the overall score and one row per device. Device statistics carry a nested
`metrics` object keyed by metric name.

## What is deliberately missing

There is no endpoint that returns raw readings, no authentication, and no
per-user scoping. Raw readings are absent because every question the platform
was built to answer is an aggregate; adding a readings endpoint would invite
full-table scans. Authentication is absent because the service was built to run
locally against a SQLite file. Both are open items, and both are why the MCP
wrapper carries an API key on its own side rather than relying on the platform.
