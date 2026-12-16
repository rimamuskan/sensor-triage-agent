# Decisions: where each kind of fact lives

The question behind this file is the one the role asks: for each fact the agent
needs, does it belong in the prompt, in a retrieval index, or behind a tool call?
Getting that wrong is expensive in different ways. A fact in the prompt that
should have been a tool call becomes a stale number the model states
confidently. A fact in the index that should have been in the prompt costs a
retrieval round trip on every single turn. A fact in a tool that should have been
in the prompt turns a one-word rule into an API dependency.

This project ended up with four stores, not three: the graph state is the fourth,
and it is where the question and the intermediate results actually live.

## The short version

| Kind of fact | Where it lives | Why | What would change the decision |
| --- | --- | --- | --- |
| Counts, scores, per-device statistics | REST tool (`list_anomalies`, `get_quality_score`, `get_device_stats`) | Changes with every upload. Must be exact, attributable and recomputable. An index of numbers would be stale within minutes and wrong without saying so. | Nothing. This is the whole reason the platform exists. |
| Which devices exist | REST tool (`/devices`) | Same reason: the set changes with each job. | Nothing. |
| Method definitions: what IQR, z-score and spike do, why the spike window is the previous one, how the quality score is weighted | RAG index | Stable prose, many small facts, only needed when someone asks "how" rather than "what". Retrieval keeps them out of the prompt and keeps provenance. | If method questions turn out to be rare, move a one-line summary into the prompt and drop the index. |
| Threshold values (`3.0`, `1.5`, `4.0`, window `7`, minimum `10` readings) | RAG index for the prose, RDF graph for the defaults, and that is a known weakness | They are part of the method prose, so they index naturally, and they are the parameters the `get_method_parameters` tool returns. But they also live in the platform's `config.py`, which means three sources of truth, one of them now queryable. | Generate both the docs and the graph from `config.py`, or expose a `get_config` tool. See open question 1 and open question 10. |
| The method vocabulary: which methods exist, which metric each runs over, what parameters and defaults each takes | RDF graph (`sensor_triage/ontology/schema.ttl`), with one query exposed as an MCP tool | Relational, stable and small: three methods, six parameters, nine method-metric edges. It used to be split between prose and the platform's constants, and neither could answer "what does spike take" without a reader or a round trip. A graph answers it exactly, and the tool needs no key and no network. | If the vocabulary shrank to a dozen facts, a JSON file would do. If it grew to include sites, maintenance windows and sensor models, it becomes the entity graph the next section describes. |
| The API surface: endpoints, parameters, status codes | Tool docstrings for the machine-readable shape; RAG index for the prose | The schema is already machine-provided by MCP, so repeating it in the prompt invites drift. The prose version ("what does 409 mean here") is a documentation question. | If the tool list grows past a handful, the prose belongs in the index only. |
| Behavioural rules: never invent a number, escalate instead of guessing, ask for a device id, retry only transient failures | Prompt | They are constraints, not knowledge. They are short, fixed, and must apply on every turn without a retrieval step. | If the rules grow into a policy library, they become a config file the prompt is built from. |
| Error codes and what they mean | Prompt (short table), duplicated in the tool envelope | The agent needs them exactly when a call has failed. A retrieval round trip at that moment adds a second thing that can fail. The envelope carries `retryable`, so the rule is mostly mechanical. | If the code list grows, move it to a tool docstring and keep the routing rule in the prompt. |
| The user's question and the intermediate tool results | Graph state | They are per-run data, not knowledge. Anything durable enough to index would be a leak of one user's run into another's retrieval. | Nothing. |
| Model and provider choice | Environment | Deployment configuration, not something the model should reason about. | Nothing. |
| What the agent is expected to do, case by case | The golden dataset (`tests/golden/cases.json`), not the prompt | A regression baseline is a test artefact. Putting it in the prompt would make the model recite its own test cases, and putting it in the index would let it quote them as facts. | If the set outgrows a single file, split it per intent, still as data. |
| Why these choices were made | This file | Written for a human reviewer, not loaded into the agent. Putting it in the index would let the agent quote its own design notes as if they were facts about the data. | Nothing. |

## One decision that changed

The spec capped the graph at three nodes, so the first version answered
documentation questions inside `write_summary`, with a branch and a helper. That
worked, and it was the wrong shape. A retrieval step has its own input (a
question and a k), its own output (passages, or a typed reason there are none)
and its own failure modes, and burying it inside the node that writes prose made
it invisible on the diagram and awkward to test on its own.

The cap was lifted and `retrieve_docs` became a fourth node. What it cost: one
more node, one more edge, two more state fields (`doc_passages`, `doc_error`) and
one more block of node tests. What it bought: a typed contract a test can call
directly, a diagram that shows where a documentation question goes, and a
`write_summary` that only writes. The standalone `python -m sensor_triage.rag`
command still works, and is still how you check the index without the agent.

Worth saying out loud in an interview, because the interesting part is not the
node. It is that the first version was defensible, the constraint was real, and
the change was made when the constraint was lifted rather than left in place out
of momentum.

## Why the ontology is small, and what changed

An earlier version of this file argued that there was no ontology here, and it
was right about the data. This project has one entity type (a reading), one
aggregate (a device) and one container (a job). Those fit in a table, and a graph
over the readings would be a slower way to answer the same questions.

It was wrong about the vocabulary. Which anomaly methods exist, which metric each
one runs over, what parameters each takes and what the defaults are: that is
relational, it is stable, and it had no home. It lived as prose in
`docs/anomaly-methods.md` for the retrieval index and as constants in the
platform's `config.py` for the code, and neither can answer "what does spike
take" without a reader or a round trip.

So the graph holds the vocabulary and nothing else: 246 triples of hand-written
Turtle, one individual per device, three SPARQL queries, and one of them exposed
as an MCP tool. `ONTOLOGY.md` has the vocabulary choice and the queries.

What it cost: a dependency (rdflib, 0.6 MB, in the base install because the MCP
server imports it), a third copy of five threshold numbers, and a graph to keep
in step with the platform's config. What it bought: one question the REST API
cannot answer, answered exactly, with no key and no network, and a vocabulary a
person can read as Turtle instead of inferring from prose.

The condition named in the earlier version, sites and maintenance windows and
sensor models, still has not happened, and the graph does not pretend it has.
There is no site in it and no reading. If the platform grows those entities, the
same graph starts carrying them and the earlier argument comes back into force:
the ontology would earn its keep on data, not only on vocabulary.

The honest limit: three of the four MCP tools are REST wrappers and one is a
graph lookup, and the agent's classifier still routes only the REST three. The
tool is exposed to any MCP client and callable in-process; wiring it into
`CLASSIFY_PROMPT` needs a fifth intent and new golden cases, so it is a next
step rather than a claim.

## Open questions

1. **Thresholds have two sources of truth.** `docs/anomaly-methods.md` states
   3.0, 1.5, 4.0, window 7 and minimum 10 readings; the platform's `config.py`
   is the real source. If someone tunes the threshold, the index keeps answering
   with the old number, confidently. *Options:* generate the numeric lines of the
   docs from `config.py` when the index is built, or add a `get_config` tool and
   keep the docs qualitative. *Lean:* generate at index time, because a stale
   number in a retrieval index is worse than no number.

2. **The device list is not exposed as a tool.** `/devices` exists but the agent
   cannot ask "which devices do you have?", so it can only learn device ids from
   an anomaly or stats result. *Lean:* add `list_devices`, one more wrapper, no
   new logic.

3. **Token counts are an approximation.** Chunk sizes are measured in words plus
   punctuation marks, not in the tokenizer the embedding model actually uses.
   Both configurations use the same counter, so the comparison holds, but the
   numbers are not what a provider would bill. *Lean:* use the model's own
   tokenizer for the experiment, keep the cheap counter for tests.

4. **The corpus is too small to test retrieval properly.** 6,115 tokens and five
   documents means hit@3 saturates at 1.00 in every configuration, as
   `docs/rag_experiment.md` records. The experiment can only discriminate on
   hit@1 and MRR. *Lean:* add the platform's own README and docs to the corpus
   before drawing conclusions about chunk size.

5. **The evaluation questions were written by the same person who wrote the
   docs**, which flatters both models. *Lean:* have someone else write ten
   questions from the docs, or generate them from headings, and re-run.

6. **Default embedding model.** The two models tied on every quality metric in
   the recorded run, and `all-MiniLM-L6-v2` built the index faster in both
   configurations, roughly 0.4s against 2.3s at 800 tokens and 1.4s against 5.3s
   at 300 (exact numbers in `docs/rag_experiment.md`). The default is still
   `bge-small-en-v1.5`. *Lean:* switch the default to
   MiniLM on the evidence available, and revisit when the corpus grows.

7. **Citations are asked for, not enforced.** The documentation prompt tells the
   model to name the document it used, and the retrieval node passes the source
   with every passage, but nothing checks that the answer did it, and answers
   built from tool data carry no citation at all. *Lean:* put the source list in
   the state next to the answer and check it in the golden set, so a missing
   citation fails the build instead of relying on a prompt.

8. **Chunk overlap is fixed at 40 tokens and was never tested.** It was chosen
   to keep a sentence from being cut in half, not measured. *Lean:* add overlap
   to the experiment matrix once the corpus is bigger.

9. **No reranker and no hybrid search.** At five documents, a reranker would be
    ceremony. *Lean:* if questions start failing on exact identifiers rather than
    meaning, add BM25 alongside the vectors before reaching for a reranker.

10. **The thresholds now have three copies.** `app/config.py`, the prose in
    `docs/anomaly-methods.md`, and `st:defaultValue` in the ontology. A test
    compares the graph with the prose, so those two cannot drift silently, but
    neither is generated from the config, which is the only one that runs.
    *Lean:* generate both from `config.py`, the same fix open question 1 wants.
    The comparison surfaced one disagreement, now closed: the prose said the
    spike reference window needs four readings, and `app/services/anomaly.py`
    computes `max(2, window // 2)`, which is three at the default window of
    seven. The prose now states the formula as well as the number, so the graph,
    the code and the docs agree, and the chunking experiment was re-run because
    the corpus changed.

11. **The ontology's device half is caller-supplied.** `build_graph()` defaults
    to the sample dataset's five device ids; nothing reads a live device list,
    because `/devices` is not wrapped as a tool (open question 2). *Lean:* have
    `list_devices` return the ids and pass them to `build_graph`, which is one
    line once the endpoint is wrapped.

12. **The OWL axioms are documented, not enforced.** rdflib does not reason, so
    the restrictions on `st:AnomalyMethod` and the `owl:hasValue` restrictions on
    the sensor types are checked by SPARQL in the test suite rather than by a
    reasoner. *Lean:* add `owlrl` and an expansion step if the graph grows past a
    vocabulary. Two checks do not justify a second dependency at this size.
