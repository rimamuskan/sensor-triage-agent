"""Load the ontology: the hand-written schema, plus one individual per device.

Two halves, kept apart on purpose.

* The **schema** (``schema.ttl``) is the stable part: sensor types, metrics,
  methods, parameters and defaults. Hand-written Turtle, read from the package.
* The **devices** are the changing part. They are added at load time from a
  list of device ids, because the set of devices changes with every ingestion
  job and a checked-in copy would be stale within a day.

That split is the whole design: the graph holds the vocabulary, and the
platform's database keeps holding the readings.
"""

from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Iterable, Sequence

from rdflib import Graph, Literal
from rdflib.namespace import RDF, SKOS

from sensor_triage.ontology.vocab import (
    DEFAULT_DEVICES,
    ONTOLOGY_IRI,
    SENSOR_TYPES,
    SOSA,
    ST,
)


def schema_text() -> str:
    """The schema as Turtle, straight from the package."""
    return (
        resources.files(__package__)
        .joinpath("schema.ttl")
        .read_text(encoding="utf-8")
    )


def load_schema() -> Graph:
    """Parse the schema into a fresh graph. No devices yet."""
    graph = Graph()
    graph.parse(data=schema_text(), format="turtle", publicID=str(ONTOLOGY_IRI))
    return graph


def device_uri(device_id: str):
    """The individual for one device, e.g. ``st:DEV-001``."""
    return ST[device_id]


def sensor_uri(device_id: str, metric_key: str):
    """The individual for one sensor on one device, e.g. ``st:DEV-001-vibration``."""
    return ST[f"{device_id}-{metric_key}"]


def add_devices(graph: Graph, device_ids: Iterable[str]) -> Graph:
    """Add one device individual per id, each hosting one sensor per metric.

    A device hosts a temperature, a vibration and a humidity sensor because the
    platform's log format has a column for each. The sensors are individuals
    rather than a direct device-to-metric link so the graph follows SOSA: a
    Platform hosts Sensors, and a Sensor observes an ObservableProperty.
    """
    for device_id in device_ids:
        device = device_uri(device_id)
        graph.add((device, RDF.type, ST.Device))
        graph.add((device, SKOS.prefLabel, Literal(device_id)))
        for metric_key, sensor_type in SENSOR_TYPES.items():
            sensor = sensor_uri(device_id, metric_key)
            graph.add((device, SOSA.hosts, sensor))
            graph.add((sensor, RDF.type, sensor_type))
            graph.add((sensor, SOSA.observes, ST[metric_key]))
            graph.add((sensor, SKOS.prefLabel, Literal(f"{device_id} {metric_key} sensor")))
    return graph


def build_graph(devices: Sequence[str] | None = None) -> Graph:
    """The schema plus the devices. ``None`` means the sample dataset's five."""
    return add_devices(load_schema(), DEFAULT_DEVICES if devices is None else devices)


@lru_cache(maxsize=1)
def default_graph() -> Graph:
    """A process-wide graph over the sample devices, built once.

    The graph is only ever read after this point, so sharing it is safe and
    keeps a tool call from re-parsing the schema on every question.
    """
    return build_graph()
