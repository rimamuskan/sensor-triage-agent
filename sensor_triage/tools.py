"""The three MCP tools, as plain async functions.

They live outside the server module so tests can call exactly the code the
model calls, without starting an MCP session. Every tool returns one of two
shapes, and never raises for a platform failure:

    {"ok": True,  "data": {...}}
    {"ok": False, "error": {"code": ..., "message": ..., "status": ...,
                            "retryable": ..., "details": {...}}}
"""

from __future__ import annotations

from typing import Any

from sensor_triage.errors import PlatformError
from sensor_triage.platform_client import SensorPlatformClient


def ok(data: dict[str, Any]) -> dict[str, Any]:
    """Wrap a successful payload."""
    return {"ok": True, "data": data}


def failure(error: PlatformError) -> dict[str, Any]:
    """Wrap a typed failure so the model can read it and decide what next."""
    return {"ok": False, "error": error.to_dict()}


async def list_anomalies(
    client: SensorPlatformClient,
    *,
    device_id: str | None = None,
    metric: str | None = None,
    from_ts: str | None = None,
    to_ts: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    """Flagged sensor readings, newest first, filterable by device, metric and window."""
    try:
        data = await client.list_anomalies(
            device_id=device_id,
            metric=metric,
            from_ts=from_ts,
            to_ts=to_ts,
            page=page,
            page_size=page_size,
        )
    except PlatformError as exc:
        return failure(exc)
    return ok(data)


async def get_quality_score(
    client: SensorPlatformClient, *, job_id: int | None = None
) -> dict[str, Any]:
    """Per-device data-quality metrics and a 0-100 score for one ingestion job."""
    try:
        data = await client.get_quality_score(job_id=job_id)
    except PlatformError as exc:
        return failure(exc)
    return ok(data)


async def get_device_stats(
    client: SensorPlatformClient,
    device_id: str,
    *,
    from_ts: str | None = None,
    to_ts: str | None = None,
) -> dict[str, Any]:
    """Per-metric statistics for one device over an optional time window."""
    try:
        data = await client.get_device_stats(device_id, from_ts=from_ts, to_ts=to_ts)
    except PlatformError as exc:
        return failure(exc)
    return ok(data)
