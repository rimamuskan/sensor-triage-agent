"""MCP server: the sensor platform, exposed as three tools.

Run it with ``python -m sensor_triage.mcp_server``. It speaks MCP over stdio,
which is how an MCP client launches it: Claude Desktop, or the LangGraph agent
built in Stage 2.

Note on naming: the MCP Python SDK renamed ``FastMCP`` to ``MCPServer`` in
v2.0. Most tutorials online still show ``from mcp.server.fastmcp import
FastMCP``, which is why requirements.txt pins ``mcp==2.3.0`` explicitly.
"""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from sensor_triage import tools
from sensor_triage.platform_client import SensorPlatformClient

server = MCPServer("sensor-triage")


@server.tool()
async def list_anomalies(
    device_id: str | None = None,
    metric: str | None = None,
    from_ts: str | None = None,
    to_ts: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> dict[str, Any]:
    """List flagged sensor readings, newest first.

    Args:
        device_id: only readings from this device, e.g. "DEV-001".
        metric: one of "temperature", "vibration" or "humidity".
        from_ts: ISO 8601 window start, inclusive, e.g. "2026-01-01T00:00:00".
        to_ts: ISO 8601 window end, inclusive.
        page: 1-based page number.
        page_size: rows per page, 1 to 200.
    """
    async with SensorPlatformClient.from_settings() as client:
        return await tools.list_anomalies(
            client,
            device_id=device_id,
            metric=metric,
            from_ts=from_ts,
            to_ts=to_ts,
            page=page,
            page_size=page_size,
        )


@server.tool()
async def get_quality_score(job_id: int | None = None) -> dict[str, Any]:
    """Data-quality report for one ingestion job, with a 0-100 score.

    Args:
        job_id: the ingestion job to report on. Omit it for the newest
            completed job.
    """
    async with SensorPlatformClient.from_settings() as client:
        return await tools.get_quality_score(client, job_id=job_id)


@server.tool()
async def get_device_stats(
    device_id: str,
    from_ts: str | None = None,
    to_ts: str | None = None,
) -> dict[str, Any]:
    """Per-metric statistics for one device: count, mean, min, max, std, median, p95.

    Args:
        device_id: the device to summarise, e.g. "DEV-001".
        from_ts: ISO 8601 window start, inclusive.
        to_ts: ISO 8601 window end, inclusive.
    """
    async with SensorPlatformClient.from_settings() as client:
        return await tools.get_device_stats(
            client, device_id, from_ts=from_ts, to_ts=to_ts
        )


def main() -> None:
    """Serve MCP over stdio until the client closes the pipe."""
    server.run()


if __name__ == "__main__":
    main()
