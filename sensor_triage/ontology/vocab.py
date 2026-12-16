"""Namespaces, and the little data the schema does not carry.

``schema.ttl`` holds the vocabulary itself: classes, properties, metrics,
methods and their parameters. This module holds what the Python side needs to
turn a device list into RDF individuals, plus the aliases a caller is likely to
type for a method name.
"""

from __future__ import annotations

from rdflib import Namespace, URIRef

ST = Namespace("https://rimamuskan.github.io/sensor-triage-agent/ontology#")
SOSA = Namespace("http://www.w3.org/ns/sosa/")
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")

#: The ontology's own IRI. A placeholder host: the graph is published as
#: schema.ttl in the repository rather than served from there.
ONTOLOGY_IRI = URIRef("https://rimamuskan.github.io/sensor-triage-agent/ontology")

#: metric key -> the sensor type that observes it. The platform's log format
#: fixes one column per sensor type, so every device carries all three.
SENSOR_TYPES: dict[str, URIRef] = {
    "temperature": ST.TemperatureSensor,
    "vibration": ST.VibrationSensor,
    "humidity": ST.HumiditySensor,
}

#: The devices the platform's sample dataset generates
#: (``scripts/generate_sample_data.py`` in rimamuskan/iot-sensor-platform).
#: Used when a caller does not pass its own list, so tests and CI need no
#: platform and no network.
DEFAULT_DEVICES: tuple[str, ...] = (
    "DEV-001",
    "DEV-002",
    "DEV-003",
    "DEV-004",
    "DEV-005",
)

#: How a caller might spell a method name -> the key an anomaly row uses.
METHOD_ALIASES: dict[str, str] = {
    "zscore": "zscore",
    "z-score": "zscore",
    "z_score": "zscore",
    "z score": "zscore",
    "iqr": "iqr",
    "spike": "spike",
}


def normalise_method(value: str) -> str | None:
    """Return the method key for a name, or ``None`` when it is not a method."""
    return METHOD_ALIASES.get((value or "").strip().lower())
