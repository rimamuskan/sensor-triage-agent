"""Shared fixtures: a fresh fake platform, a counting transport, a fake clock."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

import httpx
import pytest
from fastapi import FastAPI

from sensor_triage.platform_client import RetryPolicy, SensorPlatformClient
from tests.fake_platform import FaultPlan, create_app

TEST_KEY = "test-key"
BASE_URL = "http://platform.test"


class RecordingSleep:
    """Stands in for asyncio.sleep so tests assert backoff without waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


class CountingTransport(httpx.AsyncBaseTransport):
    """Wraps another transport and records how many requests it saw, and their URLs."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.calls = 0
        self.urls: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        self.urls.append(str(request.url))
        return await self._inner.handle_async_request(request)


@pytest.fixture
def faults() -> FaultPlan:
    return FaultPlan()


@pytest.fixture
def fake_app(faults: FaultPlan) -> FastAPI:
    return create_app(api_key=TEST_KEY, faults=faults)


@pytest.fixture
def sleep() -> RecordingSleep:
    return RecordingSleep()


MakeClient = Callable[..., tuple[SensorPlatformClient, CountingTransport]]


@pytest.fixture
def make_client(
    fake_app: FastAPI, sleep: RecordingSleep
) -> MakeClient:
    """Build a client wired to the fake platform, counting requests."""

    def _make(
        *,
        api_key: str | None = TEST_KEY,
        max_retries: int = 2,
        backoff_base: float = 0.5,
        timeout_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> tuple[SensorPlatformClient, CountingTransport]:
        inner = transport or httpx.ASGITransport(app=fake_app)
        counting = CountingTransport(inner)
        client = SensorPlatformClient(
            BASE_URL,
            api_key,
            timeout_seconds=timeout_seconds,
            retry_policy=RetryPolicy(
                max_retries=max_retries, backoff_base_seconds=backoff_base
            ),
            transport=counting,
            sleep=sleep,
        )
        return client, counting

    return _make


def timeout_transport() -> httpx.MockTransport:
    """A transport that always times out, standing in for a hung platform."""

    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated timeout", request=request)

    return httpx.MockTransport(handler)


def connection_error_transport() -> httpx.MockTransport:
    """A transport that refuses every connection."""

    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    return httpx.MockTransport(handler)


async def aclose_all(*clients: SensorPlatformClient) -> None:
    """Close clients in tests that do not use ``async with``."""
    for client in clients:
        await client.aclose()


AwaitableNone = Awaitable[None]
