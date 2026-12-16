"""Client tests: the four cases the spec asks for, plus the error mapping the
tools depend on.

1. success
2. retry then success
3. retry exhaustion
4. auth failure (wrong key, and no key at all)
"""

from __future__ import annotations

import pytest

from sensor_triage.errors import (
    AuthError,
    ConflictError,
    NotFoundError,
    UpstreamTimeout,
    UpstreamUnavailable,
    ValidationError,
)
from sensor_triage.platform_client import SensorPlatformClient
from tests.conftest import (
    BASE_URL,
    TEST_KEY,
    MakeClient,
    RecordingSleep,
    connection_error_transport,
    timeout_transport,
)


async def test_success_returns_payload(
    make_client: MakeClient, sleep: RecordingSleep
) -> None:
    """A healthy platform answers on the first try and is not retried."""
    client, counter = make_client()
    async with client:
        payload = await client.list_anomalies(device_id="DEV-001")

    assert payload["total"] == 2
    assert {row["device_id"] for row in payload["items"]} == {"DEV-001"}
    assert counter.calls == 1
    assert sleep.delays == []


async def test_retry_then_success(
    make_client: MakeClient, faults, sleep: RecordingSleep
) -> None:
    """Two 503s then a 200: three attempts, backoff doubles each time."""
    faults.fail_times = 2
    client, counter = make_client(max_retries=2, backoff_base=0.5)

    async with client:
        payload = await client.get_quality_score()

    assert payload["overall_score"] == 98.98
    assert counter.calls == 3
    assert sleep.delays == [0.5, 1.0]


async def test_retry_exhaustion(
    make_client: MakeClient, faults, sleep: RecordingSleep
) -> None:
    """A platform that never recovers raises one typed error after the last try."""
    faults.fail_times = 99
    client, counter = make_client(max_retries=2, backoff_base=0.5)

    async with client:
        with pytest.raises(UpstreamUnavailable) as excinfo:
            await client.get_device_stats("DEV-001")

    error = excinfo.value
    assert error.code == "upstream_unavailable"
    assert error.status == 503
    assert error.retryable is True
    assert counter.calls == 3
    assert sleep.delays == [0.5, 1.0]


async def test_auth_failure_not_retried(
    make_client: MakeClient, sleep: RecordingSleep
) -> None:
    """A rejected key is a 401 and is never retried."""
    client, counter = make_client(api_key="wrong-key")

    async with client:
        with pytest.raises(AuthError) as excinfo:
            await client.list_anomalies()

    assert excinfo.value.code == "auth_error"
    assert excinfo.value.status == 401
    assert counter.calls == 1
    assert sleep.delays == []


async def test_missing_key_fails_before_any_request(make_client: MakeClient) -> None:
    """No key at all is a config error, caught before the socket opens."""
    with pytest.raises(AuthError) as excinfo:
        make_client(api_key=None)

    assert excinfo.value.details["variable"] == "SENSOR_API_KEY"


async def test_unknown_device_raises_not_found(make_client: MakeClient) -> None:
    """A 404 becomes NotFoundError, with the platform's own message kept."""
    client, counter = make_client()

    async with client:
        with pytest.raises(NotFoundError) as excinfo:
            await client.get_device_stats("DEV-404")

    assert "DEV-404" in excinfo.value.message
    assert counter.calls == 1


async def test_unfinished_job_raises_conflict(make_client: MakeClient) -> None:
    """A 409 means the job exists but is not ready, which is not a 404."""
    client, _ = make_client()

    async with client:
        with pytest.raises(ConflictError) as excinfo:
            await client.get_quality_score(job_id=409)

    assert excinfo.value.status == 409


async def test_unknown_metric_raises_validation_error(make_client: MakeClient) -> None:
    """A 422 is the caller's fault, so it is not retried."""
    client, counter = make_client()

    async with client:
        with pytest.raises(ValidationError) as excinfo:
            await client.list_anomalies(metric="pressure")

    assert excinfo.value.status == 422
    assert counter.calls == 1


async def test_timeout_is_retried_then_raises(make_client: MakeClient, sleep) -> None:
    """A hung platform is retried, then reported as a timeout, not a crash."""
    client, counter = make_client(max_retries=2, transport=timeout_transport())

    async with client:
        with pytest.raises(UpstreamTimeout) as excinfo:
            await client.list_anomalies()

    assert excinfo.value.retryable is True
    assert counter.calls == 3
    assert sleep.delays == [0.5, 1.0]


async def test_connection_error_is_retried(make_client: MakeClient) -> None:
    """A refused connection is transient too."""
    client, counter = make_client(max_retries=1, transport=connection_error_transport())

    async with client:
        with pytest.raises(UpstreamUnavailable) as excinfo:
            await client.list_anomalies()

    assert counter.calls == 2
    assert excinfo.value.details["cause"] == "ConnectError"


async def test_query_params_are_forwarded_and_empty_ones_dropped(
    make_client: MakeClient,
) -> None:
    """from/to map onto the platform's aliases, and None never reaches the wire."""
    client, counter = make_client()

    async with client:
        await client.list_anomalies(
            device_id="DEV-001", from_ts="2026-01-01T00:00:00", page_size=5
        )

    url = counter.urls[0]
    assert "device_id=DEV-001" in url
    assert "from=" in url
    assert "page_size=5" in url
    assert "metric=" not in url
    assert "to=" not in url


async def test_device_id_is_url_escaped(make_client: MakeClient) -> None:
    """A device id can never change the path it is spliced into."""
    client, counter = make_client()

    async with client:
        with pytest.raises(NotFoundError):
            await client.get_device_stats("DEV 001/../admin")

    assert counter.urls[0].endswith("/stats")
    assert "DEV%20001%2F..%2Fadmin" in counter.urls[0]
