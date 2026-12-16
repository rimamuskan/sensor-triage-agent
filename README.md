# Sensor Triage Agent

A small agent over my [IoT sensor data-quality platform](https://github.com/rimamuskan/iot-sensor-platform):
it answers questions like "which devices are drifting and is the data trustworthy?"
by calling three tools instead of guessing.

Built as interview prep for an Associate Agentic Application Developer role
(LangGraph, MCP tool wrappers, RAG, golden-dataset evaluation), in four gated
stages. **Stage 1 (MCP tool wrapper) is done. Stages 2 to 4 are next.**

## What Stage 1 contains

Three MCP tools, each a typed wrapper over one REST endpoint of the platform:

| Tool | Platform endpoint | Answers |
| --- | --- | --- |
| `list_anomalies` | `GET /anomalies` | which readings were flagged, by device, metric and time window |
| `get_quality_score` | `GET /quality-report` | per-device quality metrics and a 0-100 score for one ingestion job |
| `get_device_stats` | `GET /devices/{id}/stats` | count, mean, min, max, std, median, p95 per metric for one device |

The spec asked for `get_device_history`. The platform has no raw-readings
endpoint, so the tool wraps the aggregate stats endpoint and is named after
what it actually returns.

## How a call flows

```
MCP client (Stage 2: LangGraph agent)
        |  MCP over stdio
        v
sensor_triage/mcp_server.py   three tools, typed arguments, docstrings
        |
        v
sensor_triage/tools.py        envelope: {"ok": true, "data": ...}
        |                              or {"ok": false, "error": {...}}
        v
sensor_triage/platform_client.py  API key, timeout, retries, error mapping
        |
        v
IoT sensor platform (FastAPI)
```

Two things this shape buys: the retry and failure logic is testable without MCP
in the loop, and the model always receives data, never a stack trace.

## Quickstart

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # set SENSOR_API_KEY and SENSOR_API_BASE_URL

python -m pytest -q       # 20 tests, no keys, no network
```

Try it against a stand-in platform, with no real service running:

```bash
python -m tests.fake_platform          # port 8001, key: test-key
SENSOR_API_BASE_URL=http://127.0.0.1:8001 SENSOR_API_KEY=test-key \
  python -m scripts.smoke_live
```

Against the real platform:

```bash
# in github.com/rimamuskan/iot-sensor-platform
uvicorn app.main:app --reload         # port 8000
python scripts/generate_sample_data.py
curl -s -X POST -F "file=@data/sample_sensor_data.txt;type=text/plain" \
  http://127.0.0.1:8000/upload

# in this repo
SENSOR_API_BASE_URL=http://127.0.0.1:8000 SENSOR_API_KEY=local-dev-key \
  python -m scripts.smoke_live
```

Run the MCP server itself with `python -m sensor_triage.mcp_server`. It speaks
MCP over stdio, so an MCP client launches it as a subprocess.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `SENSOR_API_BASE_URL` | `http://127.0.0.1:8000` | where the platform lives |
| `SENSOR_API_KEY` | none, required | sent as `X-API-Key`; the tools refuse to run without it |
| `SENSOR_API_TIMEOUT_SECONDS` | `5` | per-request timeout |
| `SENSOR_API_MAX_RETRIES` | `2` | retries after the first attempt, so 3 tries |
| `SENSOR_API_BACKOFF_BASE_SECONDS` | `0.5` | backoff is 0.5s, then 1s, then 2s, capped at 8s |
| `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_BASE_URL` | openai, gpt-4o-mini | used from Stage 2; tests inject a stub |

The platform itself has no auth today, so the key is enforced on the tool side
and the fake platform enforces it in tests. That keeps the auth-failure path
real rather than hypothetical.

## Failure behaviour

Every tool returns one of two shapes:

```json
{"ok": true,  "data": { ... }}
{"ok": false, "error": {"code": "not_found", "message": "...", "status": 404,
                        "retryable": false, "details": {...}}}
```

| `code` | When | Retried |
| --- | --- | --- |
| `auth_error` | key missing or rejected (401/403) | no |
| `not_found` | no such device or job (404) | no |
| `conflict` | job exists but is not finished (409) | no |
| `validation_error` | bad argument, e.g. unknown metric (400/422) | no |
| `upstream_timeout` | request timed out | yes, then reported |
| `upstream_unavailable` | 429, 5xx, or connection refused | yes, then reported |

Retries use exponential backoff and only cover transient failures. Retrying a
wrong key or a bad argument would just burn time, so those raise on the first
response.

## Tests

`python -m pytest -q` runs 20 tests in about a second, with no API keys and no
network:

- `tests/test_platform_client.py` covers the four cases the spec asked for
  (success, retry-then-success, retry exhaustion, auth failure) plus the rest of
  the error map: missing key, 404, 409, 422, timeouts, connection errors, query
  parameter forwarding, and URL escaping of the device id.
- `tests/test_tools.py` covers the envelope the model sees, including failures
  arriving as data rather than exceptions, and calls a registered tool through
  the MCP layer.
- `tests/fake_platform.py` is a FastAPI stand-in with the same endpoints and
  response shapes, plus an API-key check and fault injection. Two small test
  doubles make the retry behaviour assertable: a transport that counts requests
  and a fake sleep that records backoff delays instead of waiting.

CI runs the same suite on Python 3.11 and 3.12.

## Verified against the real platform

Run on 2026-12-16 against the real platform (job 1, the 5,016-row sample file),
through `scripts/smoke_live.py`:

| Tool | Result |
| --- | --- |
| `list_anomalies` | `ok`, total 182 flagged cells, first page returned 3 |
| `get_quality_score` | `ok`, job 1, overall score 98.98, 5,016 total / 5,000 valid / 16 rejected / 212 imputed |
| `get_device_stats("DEV-001")` | `ok`, 1,000 readings, temperature mean 31.89491, max 112.78, p95 40.5666 |
| `get_device_stats("DEV-404")` | `ok: false`, `not_found`, the platform's own message kept |

And the server itself, launched over stdio by a real MCP client
(`scripts/mcp_stdio_smoke.py`): 3 tools listed, `get_device_stats` returned
1,000 readings, an unknown device came back as `not_found` with `is_error: false`.

## Layout

```
sensor_triage/
  config.py           settings from the environment
  errors.py           typed errors with stable codes
  platform_client.py  auth, timeout, retries, error mapping
  tools.py            the three tools as plain async functions
  mcp_server.py       MCP server over stdio
tests/
  fake_platform.py    stand-in platform with auth and fault injection
  conftest.py         fixtures: fake platform, counting transport, fake clock
  test_platform_client.py
  test_tools.py
scripts/smoke_live.py     live check against a running platform
scripts/mcp_stdio_smoke.py MCP client launch, tool listing and one tool call over stdio
.github/workflows/ci.yml
```

## Notes worth knowing

- The MCP Python SDK renamed `FastMCP` to `MCPServer` in v2.0, so most tutorials
  online (`from mcp.server.fastmcp import FastMCP`) do not import against the
  pinned `mcp==2.3.0`. The rename is why the version is pinned.
- Stage 1 has no LLM in it. That is deliberate: the tools are the layer the
  model calls, and they are worth proving before an agent sits on top.

## Next

- **Stage 2** LangGraph agent: `classify_question` -> `call_tool` -> `write_summary`,
  a conditional edge that retries once then escalates, typed state, stub LLM in tests.
- **Stage 3** mini RAG: Chroma over the README and 4 short docs, a chunking
  experiment (300 vs 800 tokens, two embedding models, hit rate on 10 questions),
  plus `DECISIONS.md` on prompt vs RAG index vs REST tool.
- **Stage 4** golden dataset of 20 to 30 cases and a CI job that fails on regression.
