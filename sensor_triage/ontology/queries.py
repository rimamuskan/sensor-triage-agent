"""The three SPARQL queries, and the row shapes they return.

Each query is a named constant, so a test can run the exact text the MCP tool
runs and ONTOLOGY.md can quote it. Caller arguments are bound with
``initBindings``, never spliced into the query string: an argument is a value,
not a piece of SPARQL.
"""

from __future__ import annotations

from typing import Any

from rdflib import Graph, Literal
from rdflib.namespace import XSD

PREFIXES = """
PREFIX st:   <https://rimamuskan.github.io/sensor-triage-agent/ontology#>
PREFIX rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
PREFIX sosa: <http://www.w3.org/ns/sosa/>
"""

#: Which anomaly methods does the platform run over this metric, and what does
#: each one assume? The ``rdfs:subClassOf*`` path is what makes the class
#: hierarchy load-bearing: a method typed with a class outside it would vanish
#: from this answer.
METHODS_FOR_METRIC = (
    PREFIXES
    + """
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
"""
)

#: What parameters does this method take, and what default does each use?
METHOD_PARAMETERS = (
    PREFIXES
    + """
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
"""
)

#: Which devices carry which sensor type, and which metric does it observe?
DEVICE_SENSOR_TYPES = (
    PREFIXES
    + """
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
"""
)

QUERIES = {
    "methods_for_metric": METHODS_FOR_METRIC,
    "method_parameters": METHOD_PARAMETERS,
    "device_sensor_types": DEVICE_SENSOR_TYPES,
}


def _value(literal: Any) -> Any:
    """A SPARQL binding as a plain Python value, keeping numbers as numbers."""
    if literal is None:
        return None
    datatype = getattr(literal, "datatype", None)
    if datatype == XSD.integer:
        return int(literal)
    if datatype in (XSD.decimal, XSD.double, XSD.float):
        return float(literal)
    return str(literal)


def methods_for_metric(graph: Graph, metric: str) -> list[dict[str, Any]]:
    """Methods the platform runs over one metric, with what each assumes."""
    rows = graph.query(METHODS_FOR_METRIC, initBindings={"metricKey": Literal(metric)})
    return [
        {
            "method": str(row.methodKey),
            "label": str(row.methodLabel),
            "family": str(row.familyLabel),
            "assumption": _value(row.assumption),
        }
        for row in rows
    ]


def method_parameters(graph: Graph, method: str) -> list[dict[str, Any]]:
    """Parameters one method takes, with the default each one uses."""
    rows = graph.query(
        METHOD_PARAMETERS, initBindings={"methodKey": Literal(method)}
    )
    return [
        {
            "key": str(row.parameterKey),
            "label": str(row.parameterLabel),
            "default": _value(row.defaultValue),
            "unit": _value(row.parameterUnit),
            "config_key": _value(row.configKey),
        }
        for row in rows
    ]


def device_sensor_types(
    graph: Graph, device_id: str | None = None
) -> list[dict[str, Any]]:
    """Devices with the sensor type each carries, optionally for one device."""
    bindings = {"deviceLabel": Literal(device_id)} if device_id else {}
    rows = graph.query(DEVICE_SENSOR_TYPES, initBindings=bindings)
    return [
        {
            "device": str(row.deviceLabel),
            "sensor_type": str(row.sensorTypeLabel),
            "metric": str(row.metricKey),
        }
        for row in rows
    ]


def method_keys(graph: Graph) -> list[str]:
    """Every method key in the graph, for an error message that can be acted on."""
    rows = graph.query(
        PREFIXES
        + """
SELECT DISTINCT ?methodKey WHERE { ?method st:methodKey ?methodKey }
ORDER BY ?methodKey
"""
    )
    return [str(row.methodKey) for row in rows]
