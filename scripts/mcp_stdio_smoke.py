"""Launch the MCP server over stdio and call a tool, the way a client does.

    python -m tests.fake_platform &                       # a platform to talk to
    SENSOR_API_BASE_URL=http://127.0.0.1:8001 SENSOR_API_KEY=test-key \
      python -m scripts.mcp_stdio_smoke

This is the end-to-end check that the server entry point, the stdio transport
and the tool schemas all work together. CI does not run it (it needs a second
process); CI covers the same code paths in-process.
"""

from __future__ import annotations

import asyncio
import os
import sys

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


async def main() -> int:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "sensor_triage.mcp_server"],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            names = [tool.name for tool in listed.tools]
            print("tools listed:", names)

            result = await session.call_tool(
                "get_device_stats", {"device_id": "DEV-001"}
            )
            payload = result.structured_content or {}
            print("is_error:", result.is_error)
            print("ok:", payload.get("ok"))
            print("readings:", payload.get("data", {}).get("readings"))

            missing = await session.call_tool(
                "get_device_stats", {"device_id": "DEV-404"}
            )
            error = (missing.structured_content or {}).get("error", {})
            print("unknown device code:", error.get("code"))

            # The ontology tool needs no platform: it reads the graph.
            params = await session.call_tool(
                "get_method_parameters", {"method": "spike"}
            )
            keys = [
                row["key"]
                for row in (params.structured_content or {}).get("data", {}).get("parameters", [])
            ]
            print("spike parameters:", keys)

    expected = {
        "list_anomalies",
        "get_quality_score",
        "get_device_stats",
        "get_method_parameters",
    }
    return 0 if set(names) == expected else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
