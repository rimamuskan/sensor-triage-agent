"""Tool tests: the envelope the model sees, and the tools the server registers."""

from __future__ import annotations

import httpx

from sensor_triage import tools
from sensor_triage.mcp_server import server
from sensor_triage.platform_client import RetryPolicy, SensorPlatformClient
from tests.conftest import BASE_URL, TEST_KEY, MakeClient


async def test_list_anomalies_returns_ok_envelope(make_client: MakeClient) -> None:
    client, _ = make_client()

    async with client:
        result = await tools.list_anomalies(client, device_id="DEV-001")

    assert result["ok"] is True
    assert result["data"]["total"] == 2


async def test_get_quality_score_returns_ok_envelope(make_client: MakeClient) -> None:
    client, _ = make_client()

    async with client:
        result = await tools.get_quality_score(client)

    assert result["ok"] is True
    assert result["data"]["overall_score"] == 98.98


async def test_get_device_stats_returns_ok_envelope(make_client: MakeClient) -> None:
    client, _ = make_client()

    async with client:
        result = await tools.get_device_stats(client, "DEV-001")

    assert result["ok"] is True
    assert result["data"]["metrics"]["temperature"]["count"] == 1000


async def test_auth_failure_becomes_a_structured_error(make_client: MakeClient) -> None:
    """A bad key must come back as data the model can read, not an exception."""
    client, _ = make_client(api_key="wrong-key")

    async with client:
        result = await tools.list_anomalies(client)

    assert result["ok"] is False
    assert result["error"]["code"] == "auth_error"
    assert result["error"]["status"] == 401
    assert result["error"]["retryable"] is False
    assert "traceback" not in str(result).lower()


async def test_unknown_device_becomes_a_structured_error(
    make_client: MakeClient,
) -> None:
    client, _ = make_client()

    async with client:
        result = await tools.get_device_stats(client, "DEV-404")

    assert result["ok"] is False
    assert result["error"]["code"] == "not_found"


async def test_exhausted_retries_become_a_structured_error(
    make_client: MakeClient, faults
) -> None:
    faults.fail_times = 99
    client, counter = make_client(max_retries=2, backoff_base=0.5)

    async with client:
        result = await tools.get_device_stats(client, "DEV-001")

    assert result["ok"] is False
    assert result["error"]["code"] == "upstream_unavailable"
    assert result["error"]["retryable"] is True
    assert counter.calls == 3


async def test_server_registers_the_three_rest_tools_and_the_ontology_tool() -> None:
    """The spec says three REST tools; the ontology tool is the fourth, on purpose."""
    listed = await server.list_tools()
    assert {tool.name for tool in listed} == {
        "list_anomalies",
        "get_quality_score",
        "get_device_stats",
        "get_method_parameters",
    }


async def test_the_ontology_tool_works_with_no_platform_at_all() -> None:
    """It reads the graph, so it must not need a client, a key or a network."""
    result = await server.call_tool("get_method_parameters", {"method": "iqr"})

    assert result.is_error is False
    assert result.structured_content["ok"] is True
    assert [row["key"] for row in result.structured_content["data"]["parameters"]] == [
        "iqr_multiplier",
        "min_readings",
    ]


async def test_mcp_tool_call_returns_structured_content(
    monkeypatch, fake_app
) -> None:
    """Call the registered tool the way an MCP client does, through the protocol layer."""

    def fake_from_settings(cls, settings=None, **kwargs):
        return SensorPlatformClient(
            BASE_URL,
            TEST_KEY,
            transport=httpx.ASGITransport(app=fake_app),
            retry_policy=RetryPolicy(max_retries=0),
        )

    monkeypatch.setattr(
        SensorPlatformClient, "from_settings", classmethod(fake_from_settings)
    )

    ok = await server.call_tool("get_device_stats", {"device_id": "DEV-001"})
    assert ok.is_error is False
    assert ok.structured_content["ok"] is True
    assert ok.structured_content["data"]["readings"] == 1000

    missing = await server.call_tool("get_device_stats", {"device_id": "DEV-404"})
    assert missing.is_error is False, "a platform failure is data, not a tool error"
    assert missing.structured_content["error"]["code"] == "not_found"
