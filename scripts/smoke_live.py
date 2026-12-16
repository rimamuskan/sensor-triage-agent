"""Live check: call the three tools against a running sensor platform.

    export SENSOR_API_KEY=anything            # the platform ignores it today
    export SENSOR_API_BASE_URL=http://127.0.0.1:8000
    python -m scripts.smoke_live

Prints the real envelope each tool returns and exits non-zero if any failed.
This is a manual check, not part of CI: CI uses the in-process fake platform.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from sensor_triage import tools
from sensor_triage.platform_client import SensorPlatformClient


def show(name: str, result: dict[str, Any]) -> bool:
    """Print one envelope, trimmed, and report whether the tool succeeded."""
    print(f"\n=== {name} ===")
    print(json.dumps(result, indent=2)[:1500])
    return bool(result.get("ok"))


async def main() -> int:
    async with SensorPlatformClient.from_settings() as client:
        results = [
            ("list_anomalies", await tools.list_anomalies(client, page_size=3)),
            ("get_quality_score", await tools.get_quality_score(client)),
            ("get_device_stats", await tools.get_device_stats(client, "DEV-001")),
            ("get_device_stats (unknown)", await tools.get_device_stats(client, "DEV-404")),
        ]
    outcomes = [show(name, result) for name, result in results]
    print("\nall tools ok" if all(outcomes[:3]) else "\nsome tools failed")
    return 0 if all(outcomes[:3]) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
