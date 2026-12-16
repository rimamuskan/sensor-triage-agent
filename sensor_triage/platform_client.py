"""HTTP client for the IoT sensor platform.

The MCP tools never call the network directly: they go through this client,
which owns auth, timeouts, retries and error mapping. Keeping it in its own
module is what makes the retry and failure behaviour testable without MCP in
the loop, and it is the piece the JD calls "auth integration and failure
handling".

Retry policy: transient failures (timeouts, connection errors, 429 and 5xx)
are retried with exponential backoff, ``max_retries`` times. Client errors
(401, 403, 404, 409, 422) are raised immediately, because retrying a wrong key
or a bad argument just wastes time.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from sensor_triage.config import Settings, get_settings
from sensor_triage.errors import (
    AuthError,
    ConflictError,
    NotFoundError,
    PlatformError,
    UpstreamTimeout,
    UpstreamUnavailable,
    ValidationError,
)

SleepFn = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class RetryPolicy:
    """How many times to retry and how long to wait between attempts."""

    max_retries: int = 2
    backoff_base_seconds: float = 0.5
    max_backoff_seconds: float = 8.0
    retry_statuses: frozenset[int] = frozenset({429, 500, 502, 503, 504})

    @property
    def attempts(self) -> int:
        """Total tries, including the first one."""
        return self.max_retries + 1

    def delay_for(self, attempt: int) -> float:
        """Exponential backoff: base, 2x base, 4x base, capped at the maximum."""
        return min(
            self.max_backoff_seconds, self.backoff_base_seconds * (2**attempt)
        )


def _detail_from(response: httpx.Response) -> str:
    """Pull a readable message out of the platform's error body."""
    try:
        payload = response.json()
    except ValueError:
        return response.text[:300].strip() or f"HTTP {response.status_code}"
    if isinstance(payload, dict) and "detail" in payload:
        return str(payload["detail"])
    return f"HTTP {response.status_code}"


def error_for_status(response: httpx.Response, path: str) -> PlatformError:
    """Map an HTTP status onto one of our typed errors."""
    status = response.status_code
    detail = _detail_from(response)
    details = {"path": path, "upstream_detail": detail}
    if status in (401, 403):
        return AuthError(
            f"the platform rejected the API key ({status}): {detail}",
            status=status,
            details=details,
        )
    if status == 404:
        return NotFoundError(detail, status=status, details=details)
    if status == 409:
        return ConflictError(detail, status=status, details=details)
    if status in (400, 422):
        return ValidationError(detail, status=status, details=details)
    return UpstreamUnavailable(
        f"{path} failed with {status}: {detail}", status=status, details=details
    )


def _decode_json(response: httpx.Response, path: str) -> dict[str, Any]:
    """Decode a successful body, refusing anything that is not a JSON object."""
    try:
        payload = response.json()
    except ValueError as exc:
        raise PlatformError(
            f"{path} returned a body that is not JSON",
            status=response.status_code,
            details={"body_preview": response.text[:200]},
        ) from exc
    if not isinstance(payload, dict):
        raise PlatformError(
            f"{path} returned {type(payload).__name__}, expected a JSON object",
            status=response.status_code,
        )
    return payload


class SensorPlatformClient:
    """Async client for the three platform endpoints the tools need."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None,
        *,
        timeout_seconds: float = 5.0,
        retry_policy: RetryPolicy | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        if not api_key:
            raise AuthError(
                "SENSOR_API_KEY is not set; export it or put it in .env",
                details={"variable": "SENSOR_API_KEY"},
            )
        self._policy = retry_policy or RetryPolicy()
        self._sleep = sleep or asyncio.sleep
        self._http = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            headers={"X-API-Key": api_key, "Accept": "application/json"},
            transport=transport,
        )

    @classmethod
    def from_settings(
        cls, settings: Settings | None = None, **kwargs: Any
    ) -> "SensorPlatformClient":
        """Build a client from environment settings."""
        config = settings or get_settings()
        return cls(
            config.sensor_api_base_url,
            config.sensor_api_key,
            timeout_seconds=config.sensor_api_timeout_seconds,
            retry_policy=RetryPolicy(
                max_retries=config.sensor_api_max_retries,
                backoff_base_seconds=config.sensor_api_backoff_base_seconds,
            ),
            **kwargs,
        )

    async def __aenter__(self) -> "SensorPlatformClient":
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Release the underlying connection pool."""
        await self._http.aclose()

    # --- the three endpoints the tools wrap -------------------------------

    async def list_anomalies(
        self,
        *,
        device_id: str | None = None,
        metric: str | None = None,
        from_ts: str | None = None,
        to_ts: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        """GET /anomalies. Returns the paginated anomaly payload."""
        return await self._get(
            "/anomalies",
            params={
                "device_id": device_id,
                "metric": metric,
                "from": from_ts,
                "to": to_ts,
                "page": page,
                "page_size": page_size,
            },
        )

    async def get_quality_score(self, *, job_id: int | None = None) -> dict[str, Any]:
        """GET /quality-report. Omit ``job_id`` for the newest completed job."""
        return await self._get("/quality-report", params={"job_id": job_id})

    async def get_device_stats(
        self,
        device_id: str,
        *,
        from_ts: str | None = None,
        to_ts: str | None = None,
    ) -> dict[str, Any]:
        """GET /devices/{device_id}/stats. Aggregates per metric for one device."""
        if not device_id or not device_id.strip():
            raise ValidationError(
                "device_id is required", details={"argument": "device_id"}
            )
        path = f"/devices/{quote(device_id, safe='')}/stats"
        return await self._get(path, params={"from": from_ts, "to": to_ts})

    # --- the retry loop ---------------------------------------------------

    async def _get(
        self, path: str, *, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """GET with retries and error mapping. Raises a ``PlatformError`` subclass."""
        query = {k: v for k, v in (params or {}).items() if v is not None}
        last_error: PlatformError | None = None

        for attempt in range(self._policy.attempts):
            try:
                response = await self._http.get(path, params=query)
            except httpx.TimeoutException as exc:
                last_error = UpstreamTimeout(
                    f"{path} timed out after {self._policy.attempts} attempt(s)",
                    details={
                        "path": path,
                        "attempt": attempt + 1,
                        "cause": type(exc).__name__,
                    },
                )
            except httpx.TransportError as exc:
                last_error = UpstreamUnavailable(
                    f"could not reach the platform at {path}: {type(exc).__name__}",
                    details={
                        "path": path,
                        "attempt": attempt + 1,
                        "cause": type(exc).__name__,
                    },
                )
            else:
                if response.status_code < 400:
                    return _decode_json(response, path)
                last_error = error_for_status(response, path)
                if last_error.status not in self._policy.retry_statuses:
                    raise last_error

            if attempt == self._policy.attempts - 1:
                raise last_error
            await self._sleep(self._policy.delay_for(attempt))

        raise last_error or PlatformError(f"{path} failed without an error")
