"""The MCP tools, as plain async functions.

They live outside the server module so tests can call exactly the code the
model calls, without starting an MCP session. Every tool returns one of two
shapes, and never raises for a platform failure:

    {"ok": True,  "data": {...}}
    {"ok": False, "error": {"code": ..., "message": ..., "status": ...,
                            "retryable": ..., "details": {...}}}

The first three wrap REST endpoints. ``get_method_parameters`` does not: it
answers from the ontology in :mod:`sensor_triage.ontology`, so it needs no key,
no network and no platform. It is here rather than in the ontology package
because it has to return the same envelope as the others, and the model should
not have to know which kind of tool it just called.
"""

from __future__ import annotations

from typing import Any

from sensor_triage import ontology
from sensor_triage.errors import PlatformError, ValidationError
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


async def get_method_parameters(method: str) -> dict[str, Any]:
    """The parameters one anomaly method takes, with the default each one uses.

    Answers from the ontology, not from the platform: an anomaly row says which
    method flagged a value and its score, never the threshold behind it. The
    graph also says which platform setting each default mirrors, so a reader can
    check the number at its source.
    """
    graph = ontology.default_graph()
    key = ontology.normalise_method(method)
    rows = ontology.method_parameters(graph, key) if key else []
    if not rows:
        return failure(
            ValidationError(
                f"unknown anomaly method {method!r}",
                status=422,
                details={"valid_methods": ontology.method_keys(graph)},
            )
        )
    return ok({"method": key, "parameters": rows})
