"""A small ontology for the sensor platform: sensor types, metrics, methods.

Public surface:

* :func:`build_graph` / :func:`default_graph` build the RDF graph, from the
  hand-written schema plus one individual per device.
* :func:`methods_for_metric`, :func:`method_parameters` and
  :func:`device_sensor_types` run the three SPARQL queries.
* :data:`QUERIES` holds their text, for tests and for the write-up.

ONTOLOGY.md explains the vocabulary choice, the queries and the limits.
"""

from sensor_triage.ontology.graph import (
    add_devices,
    build_graph,
    default_graph,
    device_uri,
    load_schema,
    schema_text,
    sensor_uri,
)
from sensor_triage.ontology.queries import (
    DEVICE_SENSOR_TYPES,
    METHODS_FOR_METRIC,
    METHOD_PARAMETERS,
    QUERIES,
    device_sensor_types,
    method_keys,
    method_parameters,
    methods_for_metric,
)
from sensor_triage.ontology.vocab import (
    DEFAULT_DEVICES,
    ONTOLOGY_IRI,
    SENSOR_TYPES,
    SOSA,
    ST,
    normalise_method,
)

__all__ = [
    "DEFAULT_DEVICES",
    "DEVICE_SENSOR_TYPES",
    "METHODS_FOR_METRIC",
    "METHOD_PARAMETERS",
    "ONTOLOGY_IRI",
    "QUERIES",
    "SENSOR_TYPES",
    "SOSA",
    "ST",
    "add_devices",
    "build_graph",
    "default_graph",
    "device_sensor_types",
    "device_uri",
    "load_schema",
    "method_keys",
    "method_parameters",
    "methods_for_metric",
    "normalise_method",
    "schema_text",
    "sensor_uri",
]
