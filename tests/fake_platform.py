"""A small stand-in for the IoT sensor platform.

Same three endpoints and the same response shapes as
github.com/rimamuskan/iot-sensor-platform, with two additions the real service
does not have yet: an API-key check and fault injection. Those two make the
auth and retry tests real instead of staged.

The numbers below are fixture values, not measurements. A few are copied from
the platform's own verified sample run (1000 readings, temperature mean
31.89491, max 112.78, p95 40.5666) so the shapes match production.

Run it by hand with:  python -m tests.fake_platform
"""

from __future__ import annotations

from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status

SENSOR_METRICS = ("temperature", "vibration", "humidity")

ANOMALIES: list[dict[str, Any]] = [
    {
        "id": 1,
        "job_id": 1,
        "device_id": "DEV-001",
        "timestamp": "2026-01-01T04:12:00",
        "metric": "temperature",
        "value": 112.78,
        "method": "spike",
        "score": 5.4,
    },
    {
        "id": 2,
        "job_id": 1,
        "device_id": "DEV-001",
        "timestamp": "2026-01-01T09:31:00",
        "metric": "vibration",
        "value": 431.2,
        "method": "iqr",
        "score": 3.9,
    },
    {
        "id": 3,
        "job_id": 1,
        "device_id": "DEV-002",
        "timestamp": "2026-01-01T11:05:00",
        "metric": "temperature",
        "value": 88.4,
        "method": "zscore",
        "score": 3.2,
    },
]

QUALITY_REPORT: dict[str, Any] = {
    "job_id": 1,
    "filename": "sample_sensor_data.txt",
    "status": "completed",
    "generated_at": "2026-01-01T17:00:00",
    "total_rows": 5016,
    "valid_rows": 5000,
    "rejected_rows": 16,
    "imputed_cells": 212,
    "overall_score": 98.98,
    "devices": [
        {
            "device_id": "DEV-001",
            "readings": 1000,
            "missing_pct": 0.4,
            "imputed_pct": 0.4,
            "rejected_rows": 3,
            "outlier_pct": 1.1,
            "duplicate_timestamps": 2,
            "largest_gap_seconds": 300.0,
            "quality_score": 98.7,
        }
    ],
}

DEVICE_STATS: dict[str, dict[str, Any]] = {
    "DEV-001": {
        "device_id": "DEV-001",
        "from_timestamp": None,
        "to_timestamp": None,
        "readings": 1000,
        "latest_reading_at": "2026-01-01T16:39:00",
        "metrics": {
            "temperature": {
                "count": 1000,
                "mean": 31.89491,
                "min": 20.655,
                "max": 112.78,
                "std": 4.12,
                "median": 31.5,
                "p95": 40.5666,
            },
            "vibration": {
                "count": 1000,
                "mean": 120.0,
                "min": 10.0,
                "max": 431.2,
                "std": 25.0,
                "median": 118.0,
                "p95": 160.0,
            },
            "humidity": {
                "count": 1000,
                "mean": 55.0,
                "min": 20.0,
                "max": 90.0,
                "std": 8.0,
                "median": 55.0,
                "p95": 68.0,
            },
        },
    }
}


class FaultPlan:
    """Fails the first ``fail_times`` requests with ``status``, then behaves."""

    def __init__(self, fail_times: int = 0, status: int = 503) -> None:
        self.fail_times = fail_times
        self.status = status
        self.requests = 0

    def record(self) -> None:
        self.requests += 1

    def should_fail(self) -> bool:
        return self.requests <= self.fail_times


def create_app(api_key: str = "test-key", faults: FaultPlan | None = None) -> FastAPI:
    """Build a fresh fake platform. Each test gets its own fault counter."""
    plan = faults or FaultPlan()
    app = FastAPI(title="Fake IoT Sensor Platform")

    def fault_guard() -> None:
        plan.record()
        if plan.should_fail():
            raise HTTPException(
                status_code=plan.status, detail="injected failure for tests"
            )

    def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
        if x_api_key != api_key:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="invalid or missing API key",
            )
        return x_api_key

    guard = [Depends(fault_guard)]

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "database": "ok", "version": "1.0.0"}

    @app.get("/anomalies", dependencies=guard)
    def anomalies(
        device_id: str | None = None,
        metric: str | None = None,
        from_ts: str | None = Query(None, alias="from"),
        to_ts: str | None = Query(None, alias="to"),
        page: int = 1,
        page_size: int = 20,
        _key: str = Depends(require_api_key),
    ) -> dict[str, Any]:
        if metric is not None and metric not in SENSOR_METRICS:
            raise HTTPException(
                status_code=422,
                detail=f"unknown metric '{metric}'; expected one of {list(SENSOR_METRICS)}",
            )
        items = [
            row
            for row in ANOMALIES
            if (device_id is None or row["device_id"] == device_id)
            and (metric is None or row["metric"] == metric)
        ]
        return {"total": len(items), "page": page, "page_size": page_size, "items": items}

    @app.get("/quality-report", dependencies=guard)
    def quality_report(
        job_id: int | None = None,
        _key: str = Depends(require_api_key),
    ) -> dict[str, Any]:
        if job_id == 404:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="job not found"
            )
        if job_id == 409:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"job {job_id} is 'pending'; a quality report needs a completed job",
            )
        report = dict(QUALITY_REPORT)
        report["job_id"] = job_id if job_id is not None else 1
        return report

    @app.get("/devices/{device_id}/stats", dependencies=guard)
    def device_stats(
        device_id: str,
        from_ts: str | None = Query(None, alias="from"),
        to_ts: str | None = Query(None, alias="to"),
        _key: str = Depends(require_api_key),
    ) -> dict[str, Any]:
        stats = DEVICE_STATS.get(device_id)
        if stats is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"no readings for device '{device_id}' in the requested window",
            )
        return dict(stats)

    return app


app = create_app()


def main() -> None:
    """Run the fake platform on port 8001 for a manual poke."""
    uvicorn.run(app, host="127.0.0.1", port=8001)


if __name__ == "__main__":
    main()
