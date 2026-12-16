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
| Threshold values (`3.0`, `1.5`, `4.0`, window `7`, minimum `10` readings) | RAG index today, and that is a known weakness | They are part of the method prose, so they index naturally. But they also live in the platform's `config.py`, which means two sources of truth. | Generate the docs from `config.py` at index time, or expose a `get_config` tool. See open question 2. |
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

## Why there is no ontology here

The role mentions OWL/RDF and SPARQL. This project does not need them, and
pretending otherwise would be the wrong lesson. An ontology earns its cost when
there are many entity types with relationships that must be queried
structurally: devices belong to sites, sites have maintenance windows, a reading
belongs to a device state. This project has one entity type (a reading), one
aggregate (a device) and one container (a job). Those fit in a table, and a graph
database over them would be a slower way to answer the same questions.

What would change that: if the platform grew sites, maintenance events and
sensor models, and the questions became relational ("which sensors of this model
at this site drifted after the last service"), a small ontology with a SPARQL
endpoint would start to pay for itself, and the agent would get a fourth tool
instead of a bigger index.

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
