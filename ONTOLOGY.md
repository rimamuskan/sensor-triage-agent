# The ontology: sensor types, metrics and anomaly methods

A small RDF graph, queried with SPARQL, holding the part of this project that is
relational rather than numeric: which sensor types exist, which metrics they
report, which anomaly methods the platform runs, what parameters each method
takes, and which methods apply to which metric.

It is deliberately not a graph of the readings. Those change with every upload
and belong in the platform's database behind the REST tools. `DECISIONS.md`
records that split and why the earlier "there is no ontology here" argument was
wrong about the vocabulary while remaining right about the data.

The graph is 246 triples of hand-written Turtle (`sensor_triage/ontology/schema.ttl`)
plus 14 triples per device, added at load time from a device list. With the
sample dataset's five devices it is 316 triples.

## What is in the graph

| Part | What it is | Example |
| --- | --- | --- |
| 3 sensor types | a kind of sensor, defined by the metric it observes | `st:VibrationSensor` observes `st:vibration` |
| 3 metrics | an observable property, its unit, its plausible range and its API key | `st:temperature`, `unit:DEG_C`, -50 to 150, `"temperature"` |
| 3 methods | one individual per method, typed with its family | `st:spike` is a `st:SpikeMethod`, which is a `st:LocalWindowMethod` |
| 6 parameters | what each method reads, with the default and the config key it mirrors | `st:spikeWindow`, default 7, `IOT_SPIKE_WINDOW` |
| 9 applicability edges | which method runs over which metric | `st:iqr st:appliesTo st:humidity` |
| devices | one individual per device, each hosting three sensors | `st:DEV-001 sosa:hosts st:DEV-001-vibration` |

Three of the fourteen classes exist to make the class hierarchy mean something:

```
st:AnomalyMethod            (rdfs:subClassOf sosa:Procedure)
├── st:SeriesDistributionMethod
│   ├── st:ZScoreMethod
│   └── st:QuantileMethod
│       └── st:IQRMethod
└── st:LocalWindowMethod
    └── st:SpikeMethod
```

The first query walks that hierarchy with `rdfs:subClassOf*`, so the tree is not
decoration: a method typed with a class outside it disappears from the answer,
and a test asserts exactly that by cutting one `rdfs:subClassOf` triple.

## Why this vocabulary

**SOSA** (`http://www.w3.org/ns/sosa/`, the W3C and OGC Sensor, Observation,
Sample and Actuator vocabulary) is the standard for exactly this subject matter,
and three of its terms map straight onto the domain:

- `st:Device` is a `sosa:Platform`, because a device hosts sensors.
- `st:SensorType` is a `sosa:Sensor`, and each sensor type carries an
  `owl:hasValue` restriction on `sosa:observes`, so "a temperature sensor
  observes temperature" is an axiom rather than a comment.
- `st:AnomalyMethod` is a `sosa:Procedure`, which SOSA defines as the
  computational method applied to an observation. That is what an IQR check is.

**QUDT** (`http://qudt.org/schema/qudt/`) supplies the units, because "degrees
Celsius" and "percent" should not be strings. The platform's vibration scale is
its own, so `st:VibrationIndex` is declared as a `qudt:DimensionlessUnit`: a
unit, with no dimension and nothing to convert it to.

**SKOS** supplies `skos:prefLabel`, `skos:definition` and `skos:note`, which is
how the graph carries the prose an answer needs ("what does IQR assume?")
without inventing a documentation property.

**OWL** supplies the class axioms: the subclass tree above, the
`owl:hasValue` restrictions on the sensor types, and two restrictions on
`st:AnomalyMethod` (every method applies to some metric and takes at least one
parameter).

What was not used, and why:

- **schema.org** describes products and offers, not procedures or observable
  properties. Its `schema:measurementTechnique` is a string, which is the thing
  this graph is trying to avoid.
- **SSN** is SOSA's heavier sibling: systems, capabilities, deployment and
  operating ranges. Useful if this project modelled sensor hardware. It does not.
- **A bespoke vocabulary only.** Every term in a private namespace means nothing
  to anything else. The private namespace here holds only what has no standard
  term: methods, parameters, and the platform's own vibration scale.

`rdflib` does not reason, so none of the OWL axioms are enforced by a reasoner.
Two of the tests do the enforcing instead: one checks that every method
individual has a metric and a parameter, the other checks the restrictions are
present in the schema. That is stated here rather than left for a reader to
discover.

## The three queries

The text lives in `sensor_triage/ontology/queries.py` as `METHODS_FOR_METRIC`,
`METHOD_PARAMETERS` and `DEVICE_SENSOR_TYPES`; the tests run those exact strings
so this write-up cannot drift from the code. Arguments are bound with
`initBindings`, never spliced into the query.

### 1. Which anomaly methods does the platform run over this metric, and what does each one assume?

```sparql
SELECT DISTINCT ?methodKey ?methodLabel ?familyLabel ?assumption
WHERE {
  ?metric st:metricKey ?metricKey .
  ?method st:appliesTo ?metric ;
          st:methodKey ?methodKey ;
          skos:prefLabel ?methodLabel ;
          a ?family .
  ?family rdfs:subClassOf* st:AnomalyMethod ;
          skos:prefLabel ?familyLabel .
  OPTIONAL { ?method skos:note ?assumption }
}
ORDER BY ?methodKey
```

On the real graph, for `vibration` (identical for `temperature` and `humidity`):

| method | label | family | assumption (shortened) |
| --- | --- | --- | --- |
| `iqr` | IQR | IQR method | quantiles, so extreme values cannot inflate the scale; flags far more cells than z-score on skewed vibration data |
| `spike` | spike | Spike method | the reference window is the readings before the current one; the scale is the device's own standard deviation, not the window's |
| `zscore` | z-score | Z-score method | assumes roughly symmetric data; a long tail inflates the standard deviation and hides real outliers |

All three methods run on all three metrics, which is what the platform does and
what this answer says. The interesting column is the last one: it is the reason
the graph beats a list of names.

### 2. What parameters does this method take, and what default does each use?

```sparql
SELECT ?methodKey ?methodLabel ?parameterKey ?parameterLabel ?defaultValue
       ?parameterUnit ?configKey
WHERE {
  ?method st:methodKey ?methodKey ;
          skos:prefLabel ?methodLabel ;
          st:hasParameter ?parameter .
  ?parameter st:parameterKey ?parameterKey ;
             skos:prefLabel ?parameterLabel ;
             st:defaultValue ?defaultValue .
  OPTIONAL { ?parameter st:parameterUnit ?parameterUnit }
  OPTIONAL { ?parameter st:configKey ?configKey }
}
ORDER BY ?parameterKey
```

On the real graph, for `spike`:

| parameter | default | unit | config key |
| --- | --- | --- | --- |
| `min_prior_readings` | 3 | readings | (none: computed) |
| `min_readings` | 10 | readings | `IOT_MIN_READINGS_FOR_ANOMALY` |
| `spike_std_threshold` | 4.0 | device standard deviations | `IOT_SPIKE_STD_THRESHOLD` |
| `spike_window` | 7 | readings | `IOT_SPIKE_WINDOW` |

And for the other two:

| method | parameters and defaults |
| --- | --- |
| `zscore` | `zscore_threshold` 3.0 standard deviations (`IOT_ZSCORE_THRESHOLD`), `std_ddof` 0, `min_readings` 10 |
| `iqr` | `iqr_multiplier` 1.5 IQR multiples (`IOT_IQR_MULTIPLIER`), `min_readings` 10 |

`std_ddof` and `min_prior_readings` have no `st:configKey` on purpose: they are
fixed in `app/services/anomaly.py`, not read from config, and the graph says so
instead of pretending every number is tunable.

### 3. Which devices carry which sensor type?

```sparql
SELECT ?deviceLabel ?sensorTypeLabel ?metricKey
WHERE {
  ?device a st:Device ;
          skos:prefLabel ?deviceLabel ;
          sosa:hosts ?sensor .
  ?sensor a ?sensorType ;
          sosa:observes ?metric .
  ?sensorType rdfs:subClassOf* st:SensorType ;
              skos:prefLabel ?sensorTypeLabel .
  ?metric st:metricKey ?metricKey .
}
ORDER BY ?deviceLabel ?metricKey
```

On the real graph, built from the device ids in the platform's generated sample
file, 15 rows, three per device:

| device | sensor type | metric |
| --- | --- | --- |
| DEV-001 | Humidity sensor | humidity |
| DEV-001 | Temperature sensor | temperature |
| DEV-001 | Vibration sensor | vibration |
| DEV-002 | ... | ... |

The honest reading of that answer: it is uniform, because the platform's log
format has one column per sensor type, so every device carries all three. The
query is worth keeping because it answers from the schema rather than from a
sample of rows, and it stops being uniform the day the platform grows a device
that reports only two metrics. It is not worth a tool, because a device list
endpoint would answer the same question more directly (open question 2 in
`DECISIONS.md`).

## The one query that is also a tool

`get_method_parameters(method)` is registered on the MCP server and answers from
query 2. It is the one of the three that answers something the REST API cannot:
an anomaly row carries the method's name and its score, never the threshold
behind it. Asking `/anomalies` why a value was flagged gets you `spike`, `5.4`
and nothing else. The tool turns that into "flagged above 4.0 device standard
deviations, measured against the median of the previous 7 readings".

It needs no API key, no network and no platform, which makes it the cheapest
tool on the server. A test asserts it works with no client configured at all.

The other two stay documented and tested. They were not exposed for different
reasons:

- Query 1 (methods for a metric) overlaps the documentation index, which already
  answers "how do the methods work" in prose, and its answer is the same three
  names for every metric.
- Query 3 (devices and sensor types) wants a device list endpoint, not a tool
  over a caller-supplied list.

One thing this does not do: the LangGraph agent's classifier still routes only
the three REST tools. The ontology tool is exposed to any MCP client, and the
in-process agent imports `sensor_triage.tools` directly, so wiring it would mean
a fifth intent in `CLASSIFY_PROMPT`, a new field on `Classification`, and new
golden cases. That is a real change with a real cost, and it is listed as a next
step rather than half-done here.

## Where the numbers come from

Every default in the graph was read from the platform's `app/config.py` on
2026-12-17, and each one that is configurable names its environment variable in
`st:configKey`. The docs are the second hand-written copy of the same numbers
(`docs/anomaly-methods.md` states 3.0, 1.5, 4.0, a window of 7 and a minimum of
10 readings), so a test compares the two: change the graph without changing the
prose, or the other way round, and the build fails.

One disagreement came out of that comparison, and it is now closed. The prose
used to say the spike check needs "min 4 available" readings in its reference
window, while the code computes `min_periods = max(2, window // 2)`, which is 3
at the default window of 7. `docs/anomaly-methods.md` now states that formula
and the 3 it produces, the graph records the same number, and the test checks
the formula, the number and the graph value together. Editing that document
changes the retrieval corpus, so the chunking experiment in
`docs/rag_experiment.md` was re-run in the same change.

## What it deliberately does not model

- **Readings, anomalies, jobs and quality scores.** Rows, not vocabulary. They
  change every upload, they need exactness and recomputation, and the REST tools
  already own them.
- **The site, maintenance window and sensor-model entities** that
  `DECISIONS.md` named as the trigger for a bigger ontology. The platform still
  has none of them, so the graph stays small.
- **Anomaly instances.** The graph says `spike` flags when a score exceeds 4.0.
  It does not say that DEV-001 was flagged at 04:12. That is data.

## Running it

```bash
python -m sensor_triage.ontology                     # what is in the graph
python -m sensor_triage.ontology --metric vibration   # query 1
python -m sensor_triage.ontology --method spike       # query 2
python -m sensor_triage.ontology --devices DEV-001    # query 3
python -m sensor_triage.ontology --turtle /tmp/graph.ttl
```

From Python:

```python
from sensor_triage import ontology

graph = ontology.build_graph(["DEV-001"])          # or no argument for the sample five
ontology.methods_for_metric(graph, "vibration")
ontology.method_parameters(graph, "spike")
ontology.device_sensor_types(graph)
```

## Limits

- **The device half is caller-supplied.** The default list is the sample
  dataset's five devices. Point it at a real platform's device list and it is
  current; leave it alone and it describes the sample data, which is what the
  README's verified runs describe too.
- **Hand-maintained, not generated.** A tool that read `app/config.py` at build
  time would be better and is blocked on the two repositories being separate.
  Until then, the drift test is the guard.
- **No reasoner.** OWL axioms document intent; tests enforce the parts that
  matter. `owlrl` would be a second dependency for two checks.
- **The namespace IRI is a placeholder.** `https://rimamuskan.github.io/sensor-triage-agent/ontology#`
  is not served from anywhere. The artefact is `schema.ttl` in this repository,
  and the IRI is there so the terms are globally unique.
