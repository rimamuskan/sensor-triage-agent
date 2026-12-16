# Sensor Triage Agent

A small agent over my [IoT sensor data-quality platform](https://github.com/rimamuskan/iot-sensor-platform):
it answers questions like "which devices are drifting and is the data trustworthy?"
by calling tools instead of guessing, and says plainly when it could not get
the data.

Built as interview prep for an Associate Agentic Application Developer role
(LangGraph, MCP tool wrappers, RAG, OWL/RDF and SPARQL, golden-dataset
evaluation), in four gated stages. **All four stages are done**, and a small
ontology layer was added after them.

## Stage 1: the MCP tools

Three MCP tools, each a typed wrapper over one REST endpoint of the platform:

| Tool | Platform endpoint | Answers |
| --- | --- | --- |
| `list_anomalies` | `GET /anomalies` | which readings were flagged, by device, metric and time window |
| `get_quality_score` | `GET /quality-report` | per-device quality metrics and a 0-100 score for one ingestion job |
| `get_device_stats` | `GET /devices/{id}/stats` | count, mean, min, max, std, median, p95 per metric for one device |

The spec asked for `get_device_history`. The platform has no raw-readings
endpoint, so the tool wraps the aggregate stats endpoint and is named after what
it actually returns.

## Stage 2: the agent

LangGraph runs three nodes over one typed state. LangGraph is a library for
wiring a small state machine: you declare nodes (plain functions that take state
and return the fields they changed), edges between them, and conditional edges
that pick the next node from the current state. It handles the loop, the state
merging and the stopping condition, so the agent logic stays ordinary Python you
can unit test.

```mermaid
flowchart TD
    START([question]) --> classify_question
    classify_question -->|tool found| call_tool
    classify_question -->|documentation question| retrieve_docs
    classify_question -->|no tool, or a missing detail| write_summary
    call_tool -->|ok| write_summary
    call_tool -->|retryable failure, attempts < 2| call_tool
    call_tool -->|permanent failure, or out of attempts| write_summary
    retrieve_docs --> write_summary
    write_summary --> END([answer, or escalation])
```

Same thing as text, for a terminal:

```
START -> classify_question -+-> call_tool -+-> write_summary -> END
                            |              |
                            |              +-> call_tool   (retry once, if retryable)
                            +-> retrieve_docs -> write_summary
                            \-> write_summary  (nothing to look up)
```

| Node | What it does | Uses the model |
| --- | --- | --- |
| `classify_question` | turns the question into a tool name and typed arguments, or says it is a documentation question | yes, once |
| `call_tool` | runs that tool, counts the attempt, keeps the envelope | no |
| `retrieve_docs` | takes a `DocsQuery` (question plus k) and returns a `DocsResult` (passages, or a typed reason there are none) | no |
| `write_summary` | writes the answer from the data or the passages, or escalates honestly | yes, when there is something to say |

Four nodes. The spec capped the graph at three, and the docs lookup first lived
inside `write_summary`; the cap was lifted so retrieval has its own typed input
and output and its own place on the diagram. `DECISIONS.md` records that decision
and its cost: one more edge, one more state value, one more node to test.

**Failure path.** If the tool returns an error marked `retryable` and this was
the first attempt, the conditional edge sends it back to `call_tool` once. If it
fails again, or if the error is permanent (`not_found`, `auth_error`), the graph
goes straight to `write_summary`, which returns:

> I could not retrieve data from the sensor platform after 2 attempt(s), so I
> have no numbers to report. Cause: upstream_unavailable (could not reach the
> platform at /anomalies: ConnectError). Nothing here is estimated or filled in.

Retrying a 404 or a rejected key would just fail twice, so only transient errors
get the second attempt. That is a deliberate change from "always retry once".

**No tool needed.** If the question is out of scope, or asks about a device
without naming one, the classifier returns no tool, `call_tool` never runs, and
the answer asks for the missing detail.

**Documentation questions.** "How is the z-score threshold used?" is not a data
question, so it goes to `retrieve_docs`, which searches the index described
below. No platform call is made, and the answer names the document it came from.

**A failing model does not crash the run.** If the model call fails at
classification, the answer says the model call failed and that nothing was
retrieved. If it fails while writing the summary, the answer says so and returns
the raw tool result unedited, because the data was real and worth keeping.

**The model is swappable.** `sensor_triage/agent/llm.py` defines a two-method
protocol (`classify`, `summarise`). The real implementation posts to any
OpenAI-shaped `/chat/completions` endpoint, so OpenAI, Groq, OpenRouter, Ollama
or vLLM is an environment variable. Tests pass a stub with the same two methods,
so the whole graph is tested with no key and no network.

## Stage 3: retrieval over the docs

`list_anomalies` answers "what is happening"; it cannot answer "how is the
z-score threshold used". That is a documentation question, so the project has a
small retrieval index over its own writing: the README plus four documents on
sensor types, anomaly methods, data quality and the API.

Chroma is a vector database that runs in-process: it stores chunks, their
vectors and their metadata, and does nearest-neighbour search over them. You do
not need a server, and the whole index here is 31 chunks. The embedding model
turns text into a vector; retrieval ranks chunks by cosine similarity to the
question's vector.

The point of the hit-rate experiment is that neither chunk size nor model can be
argued about, only measured: a chunk that is too large buries the answering
sentence among unrelated ones, a chunk that is too small splits an answer across
two retrievals, and a weaker embedding model puts the right document lower in
the list. A hit here means the document that should answer the question appears
in the top k, which is a property you can count.

The run recorded in `docs/rag_experiment.md` (2026-12-17, five documents, 7,786
tokens, ten questions):

| Model | Chunk tokens | Chunks | hit@1 | hit@3 | MRR |
| --- | --- | --- | --- | --- | --- |
| `BAAI/bge-small-en-v1.5` | 300 | 31 | 0.90 | 1.00 | 0.950 |
| `BAAI/bge-small-en-v1.5` | 800 | 12 | 0.80 | 1.00 | 0.883 |
| `sentence-transformers/all-MiniLM-L6-v2` | 300 | 31 | 0.90 | 1.00 | 0.950 |
| `sentence-transformers/all-MiniLM-L6-v2` | 800 | 12 | 0.70 | 1.00 | 0.833 |

Read that honestly: 300-token chunks beat 800 on hit@1 for both models, the two
models tied at 300 tokens and `bge-small-en-v1.5` led at 800, and hit@3 hit 1.00
everywhere, which means hit@3 proves nothing at this corpus size. Ten questions
is also a small sample. The full write-up records which document came first on
each miss, and the caveats are in the file rather than in a footnote.

Embeddings run through fastembed, which uses ONNX rather than torch, so a model
is about 100 MB instead of a gigabyte of PyTorch. Tests use a dependency-free
hashing embedder, so CI never downloads a model.

```bash
pip install -r requirements.txt -r requirements-rag.txt
python -m sensor_triage.rag "why does the spike check use the previous window?" --rebuild
python -m scripts.rag_experiment          # re-runs the experiment and rewrites the doc
```

Retrieval is the `retrieve_docs` node, and the index also has its own command
line for poking at it directly. `DECISIONS.md` records where each kind of fact
belongs (prompt, index, tool, state), why the ontology below is deliberately
small, and what is still open.

## Stage 4: the golden dataset

A golden dataset is a fixed list of questions with the answer each one should
produce: which tool, which arguments, what the answer must contain. You run it
after every change and the build fails when behaviour moves. It beats eyeballing
because eyeballing tests the cases you happen to remember on the day you happen
to look, while a golden set tests all of them every time, including the ones that
only fail on a bad day: a dead platform, a rejected key, an unknown device.

`tests/golden/cases.json` holds 25 cases:

| Kind | Cases | What they pin down |
| --- | --- | --- |
| tool selection | 10 | which tool, and which arguments, for filters, windows and job ids |
| error paths | 6 | unknown device, no anomalies, platform down, bad key, unfinished job, missing job |
| ambiguity and scope | 2 | a device question with no device, and a question outside the platform |
| documentation | 7 | no tool call, and the right document answering |

Each case asserts the final status, the tool, the argument keys, the attempt
count where it matters, and keywords the answer must contain. CI runs the file as
its own step, so a regression shows up by case id in the workflow log.

```bash
python -m scripts.run_golden            # 25/25, stand-in model, no keys, no network
python -m scripts.run_golden --live     # the same cases against the real model
```

Two limits, written into the code and the case notes. In CI the model is a
deterministic stand-in (`sensor_triage/evals/stub_model.py`), so the suite locks
the plumbing: routing, argument passing, retry, escalation and answer assembly.
`--live` measures the model instead, and skips the answer keywords because those
come from the fake platform's fixtures. The documentation cases assert which
document answered rather than the exact wording, because chunk boundaries move
whenever the docs change.

## Stage 5: a small ontology

The four stages above answer questions about numbers. None of them can answer a
question about the platform's own vocabulary: which anomaly methods run over
the humidity metric, what the spike check's window is set to, which sensor type
a device carries. That knowledge lived in two places, prose in `docs/` and
constants in the platform's `config.py`, and neither is queryable.

`sensor_triage/ontology/schema.ttl` models it as RDF: three sensor types, three
metrics with their units and plausible ranges, the three anomaly methods as
individuals in a class hierarchy, the parameters each method takes with its
default, and which methods apply to which metric. `ONTOLOGY.md` has the
vocabulary choice (SOSA for sensors and procedures, QUDT for units, SKOS for
labels, OWL for the class axioms), the query text, and what each answer looks
like on the real graph.

Three queries, each one a question a person would actually ask:

| Query | Answers | Where it lives |
| --- | --- | --- |
| methods for a metric | which methods run over `vibration`, and what each one assumes | documented and tested |
| method parameters | what `spike` takes, and what each default is | the MCP tool `get_method_parameters` |
| devices and sensor types | which sensor types a device carries | documented and tested |

Only the second is a tool, and it is the one the REST API genuinely cannot
answer: an anomaly row carries the method's name and its score, never the
threshold behind it. It needs no key and no network, because it reads the graph.

```bash
python -m sensor_triage.ontology --metric vibration   # which methods apply
python -m sensor_triage.ontology --method spike       # parameters and defaults
python -m sensor_triage.ontology --devices DEV-001    # sensor types per device
```

rdflib is a 0.6 MB pure-Python wheel with no model download, and the MCP server
imports it to serve that tool, so it sits in `requirements.txt` rather than an
optional extra: an extra would leave the fourth tool silently unavailable to
anyone who installed only the defaults.

The graph is not a copy of the database. Readings, anomaly rows, jobs and
quality scores stay in the platform and behind the REST tools; what the graph
holds is the vocabulary, which is the part that was relational all along.

## How a call flows

```
python -m sensor_triage.agent "..."        or any MCP client
        |
        v
sensor_triage/agent/graph.py   classify -> call_tool -> write_summary
        |
        v
sensor_triage/tools.py         {"ok": true, "data": ...} or {"ok": false, "error": {...}}
        |
        v
sensor_triage/platform_client.py  API key, timeout, retries, error mapping
        |
        v
IoT sensor platform (FastAPI), or sensor_triage/mcp_server.py for an MCP client
```

The fourth MCP tool skips that stack. `get_method_parameters` reads the RDF graph
in `sensor_triage/ontology/` and returns the same envelope, so a client sees no
difference and the tool still works with the platform down.

## Quickstart

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-rag.txt

cp .env.example .env      # set SENSOR_API_KEY, and LLM_API_KEY for real answers

python -m pytest          # 140 tests, no keys, no network, no model downloads
```

Ask the agent something, against a stand-in platform:

```bash
python -m tests.fake_platform          # port 8001, key: test-key
SENSOR_API_BASE_URL=http://127.0.0.1:8001 SENSOR_API_KEY=test-key \
LLM_API_KEY=sk-... \
  python -m sensor_triage.agent "which readings were flagged on DEV-001?" --trace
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
LLM_API_KEY=sk-... \
  python -m sensor_triage.agent "what is the data quality score for the last job?"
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
| `LLM_BASE_URL` | `https://api.openai.com/v1` | any OpenAI-shaped endpoint |
| `LLM_MODEL` | `gpt-4o-mini` | model name for that endpoint |
| `LLM_API_KEY` | none | required only for real answers; tests inject a stub |
| `LLM_PROVIDER` | `openai` | label only, kept for readability in `.env` |

The platform itself has no auth today, so the key is enforced on the tool side
and the fake platform enforces it in tests. That keeps the auth-failure path real
rather than hypothetical.

## Failure behaviour

Every tool returns one of two shapes, and the agent treats both as data:

```json
{"ok": true,  "data": { ... }}
{"ok": false, "error": {"code": "not_found", "message": "...", "status": 404,
                        "retryable": false, "details": {...}}}
```

| `code` | When | Retried by the client |
| --- | --- | --- |
| `auth_error` | key missing or rejected (401/403) | no |
| `not_found` | no such device or job (404) | no |
| `conflict` | job exists but is not finished (409) | no |
| `validation_error` | bad argument, e.g. unknown metric (400/422) | no |
| `upstream_timeout` | request timed out | yes, then reported |
| `upstream_unavailable` | 429, 5xx, or connection refused | yes, then reported |
| `llm_error` | the model call failed or returned junk | no |

Two retry layers, doing different jobs: the client retries the same HTTP request
to ride out a blip, and the graph retries the tool call once before escalating so
a bad minute cannot turn into a wrong answer. Neither layer retries a wrong key
or a bad argument.

## Tests

`python -m pytest` runs 140 tests in about two seconds, with no API keys and no
network:

- `tests/test_platform_client.py` covers success, retry-then-success, retry
  exhaustion and auth failure, plus the rest of the error map: missing key, 404,
  409, 422, timeouts, connection errors, query parameter forwarding and URL
  escaping of the device id.
- `tests/test_tools.py` covers the envelope the model sees, and calls a
  registered tool through the MCP layer.
- `tests/test_agent.py` tests each node alone (including that a node does not
  mutate the state it was given), then whole graph runs: answered, retried then
  escalated, permanent failure not retried, out-of-scope question with zero tool
  calls, a failing model at classification and at summary, and a check that the
  graph still has exactly three nodes.
- `tests/test_llm.py` checks the provider client against a mock transport: the
  request body, the JSON-mode classification, the summary prompt, and typed
  errors for a 429, junk output and a missing key.
- `tests/test_chunking.py` covers the chunker: the token budget is respected,
  no sentence is lost, neighbouring chunks overlap, an oversized sentence is
  split rather than dropped, and chunking is deterministic.
- `tests/test_rag.py` builds a real Chroma index over the real docs with the
  hashing embedder and checks retrieval, k, rebuild behaviour and an empty build.
- `tests/test_experiment.py` covers the scoring functions and the generated
  document, so the table cannot drift from the numbers.
- `tests/test_ontology.py` runs the three SPARQL queries against the real graph
  and asserts the exact rows: the methods for a metric, the parameters and
  defaults for each method, the fifteen device and sensor-type rows. It also
  checks that cutting one `rdfs:subClassOf` triple drops a method from query 1,
  that the graph's defaults still match the numbers in
  `docs/anomaly-methods.md`, and that the tool returns `validation_error` with
  the valid method names when it is handed a method that does not exist.
- `tests/test_golden.py` runs all 25 golden cases and checks the dataset itself:
  size, unique ids, the edge cases the spec named, and that no case asserts
  nothing.
- `tests/fake_platform.py` is a FastAPI stand-in with the same endpoints and
  response shapes, plus an API-key check and fault injection. `tests/stubs.py`
  holds the stub model. A counting transport and a fake clock make retries
  assertable without sleeping.

CI runs the same suite on Python 3.11 and 3.12.

## Verified against the real platform

Tools, run on 2026-12-16 against the real platform (job 1, the 5,016-row sample
file) through `scripts/smoke_live.py`:

| Tool | Result |
| --- | --- |
| `list_anomalies` | `ok`, 182 flagged cells in total, first page returned 3 |
| `get_quality_score` | `ok`, job 1, overall score 98.98, 5,016 total / 5,000 valid / 16 rejected / 212 imputed |
| `get_device_stats("DEV-001")` | `ok`, 1,000 readings, temperature mean 31.89491, max 112.78, p95 40.5666 |
| `get_device_stats("DEV-404")` | `ok: false`, `not_found`, the platform's own message kept |

The MCP server itself, launched over stdio by a real MCP client
(`scripts/mcp_stdio_smoke.py`): 3 tools listed, `get_device_stats` returned 1,000
readings, an unknown device came back as `not_found` with `is_error: false`.

The graph, run against the same real platform with a scripted model (no
`LLM_API_KEY` on that machine, so the model half is stubbed and the tool data is
real):

| Question | Result |
| --- | --- |
| anomalies on DEV-001 | answered, 1 attempt, 24 flagged cells handed to the summary step |
| quality score for the last job | answered, 1 attempt, job 1, score 98.98 |
| stats for DEV-001 | answered, 1 attempt, 1,000 readings |
| stats for DEV-404 | escalated after 1 attempt, `not_found`, no retry |
| anomalies with the platform unreachable | escalated after 2 attempts, `upstream_unavailable` |
| "what is the weather in Kolkata?" | escalated with zero tool calls, asks for a device or a supported question |

## Layout

```
sensor_triage/
  config.py           settings from the environment
  errors.py           typed errors with stable codes
  platform_client.py  auth, timeout, retries, error mapping
  tools.py            the tools as plain async functions, one ontology-backed
  mcp_server.py       MCP server over stdio
  ontology/
    schema.ttl        the vocabulary as hand-written Turtle: types, metrics, methods
    graph.py          parse the schema, add one individual per device
    queries.py        the three SPARQL queries and the rows they return
    vocab.py          namespaces, sensor-type map, the sample device ids
    __main__.py       ask the graph a question from the command line
  agent/
    state.py          AgentState and Classification
    llm.py            the model protocol, and an OpenAI-compatible client
    nodes.py          the three nodes, the routing rules, the messages
    graph.py          the graph, compiled with its dependencies bound in
    __main__.py       ask one question from the command line
tests/
  golden/cases.json   the 25 golden cases
  test_golden.py      one test per case, plus checks on the dataset itself
  fake_platform.py    stand-in platform with auth and fault injection
  stubs.py            stub model
  conftest.py         fixtures: fake platform, counting transport, fake clock
  test_platform_client.py
  test_tools.py
  test_agent.py
  test_llm.py
  test_chunking.py
  test_rag.py
  test_experiment.py
  test_ontology.py    the graph, the three queries, and the tool built on one
  evals/
    golden.py         the case model, the checks, the runner
    stub_model.py     keyword routing stand-in, used by the golden runner
  rag/
    chunking.py       sentence packing, token budget, overlap
    embeddings.py     fastembed models, and a hashing embedder for tests
    store.py          the Chroma collection and retrieval
    evaluate.py       hit@k and MRR, as pure functions
    __main__.py       ask the docs a question
docs/
  sensor-types.md     metrics, units, ranges, the log format
  anomaly-methods.md  IQR, z-score, spike, and what they miss
  data-quality.md     validation, cleaning, the quality score
  platform-api.md     the eight endpoints and their status codes
  rag_experiment.md   the chunking experiment, generated from the run
DECISIONS.md          prompt vs index vs tool, per kind of fact, plus open questions
ONTOLOGY.md           the ontology: vocabulary choice, the three queries, limits
scripts/rag_experiment.py  the experiment itself
scripts/run_golden.py      the golden dataset, stand-in or live
scripts/smoke_live.py      live check of the three tools
scripts/mcp_stdio_smoke.py MCP client launch and one tool call over stdio
.github/workflows/ci.yml
```

## Notes worth knowing

- The MCP Python SDK renamed `FastMCP` to `MCPServer` in v2.0, so most tutorials
  online (`from mcp.server.fastmcp import FastMCP`) do not import against the
  pinned `mcp==2.3.0`. The rename is why the version is pinned.
- The provider call is a small httpx client rather than a framework wrapper, so
  LangGraph is the only framework here and a test can swap the model without
  patching anything.

## Where it could go next

- Generate the numeric lines of the docs from the platform's `config.py` so the
  index cannot quote a stale threshold (open question 1 in `DECISIONS.md`), and
  generate the ontology's defaults from the same place (open question 10).
- Route the classifier to `get_method_parameters`, so the in-process agent can
  answer a method-parameter question without a documentation round trip. It
  needs a fifth intent, a field on `Classification` and new golden cases.
- Add the platform's own README and docs to the corpus and re-run the chunking
  experiment at a size where hit@3 can discriminate.
- Add a `list_devices` tool, so "which devices do you have?" stops being an
  unanswerable question, and the ontology's device half can come from it.
- Swap the default embedding model to the cheaper one that tied on quality, once
  a bigger corpus confirms the tie.
