"""Ontology tests: the graph, the three queries, and the tool built on one.

The rows are asserted exactly, not just for "it did not throw". A query that
returns the wrong rows is worse than one that errors, because the agent would
answer from it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Literal, Namespace
from rdflib.namespace import OWL, RDF, RDFS

from sensor_triage import ontology, tools
from sensor_triage.ontology import queries
from sensor_triage.ontology.queries import PREFIXES
from sensor_triage.ontology.vocab import ST

QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")


@pytest.fixture(scope="module")
def graph() -> Graph:
    """One graph for the whole module: it is read-only after it is built."""
    return ontology.build_graph()


# ---------------------------------------------------------------------------
# The graph itself
# ---------------------------------------------------------------------------


def test_the_schema_parses_and_declares_itself(graph: Graph) -> None:
    ontology_node = ontology.ONTOLOGY_IRI
    assert (ontology_node, RDF.type, OWL.Ontology) in graph
    version = graph.value(ontology_node, OWL.versionInfo)
    assert version is not None and str(version) == "0.1.0"


def test_the_graph_is_real_rdf_and_survives_a_round_trip(graph: Graph) -> None:
    """Serialise and re-parse: a dict wearing a costume would not come back."""
    reparsed = Graph()
    reparsed.parse(data=graph.serialize(format="turtle"), format="turtle")

    assert len(reparsed) == len(graph)
    assert (ST.zscore, RDF.type, ST.ZScoreMethod) in reparsed


def test_every_metric_has_a_unit_a_range_and_a_key(graph: Graph) -> None:
    expected = {
        ST.temperature: (UNIT.DEG_C, -50.0, 150.0, "temperature"),
        ST.vibration: (ST.VibrationIndex, 0.0, 500.0, "vibration"),
        ST.humidity: (UNIT.PERCENT, 0.0, 100.0, "humidity"),
    }
    for metric, (unit, low, high, key) in expected.items():
        assert graph.value(metric, ST.unit) == unit
        assert float(graph.value(metric, ST.plausibleMin)) == low
        assert float(graph.value(metric, ST.plausibleMax)) == high
        assert str(graph.value(metric, ST.metricKey)) == key


def test_the_vibration_unit_is_declared_as_a_dimensionless_qudt_unit(graph: Graph) -> None:
    """The platform's own scale: a unit, with no dimension and no conversion."""
    assert (ST.VibrationIndex, RDF.type, QUDT.DimensionlessUnit) in graph
    assert (ST.temperature, ST.unit, UNIT.DEG_C) in graph
    assert (ST.humidity, ST.unit, UNIT.PERCENT) in graph


def test_every_named_individual_has_a_label(graph: Graph) -> None:
    """An unlabelled entity is unusable in an answer, so none are allowed."""
    unlabelled = list(
        graph.query(
            PREFIXES
            + """
SELECT DISTINCT ?entity WHERE {
  { ?entity a st:Metric }
  UNION { ?entity a st:MethodParameter }
  UNION { ?entity a ?method . ?method rdfs:subClassOf* st:AnomalyMethod }
  UNION { ?entity a ?sensor . ?sensor rdfs:subClassOf* st:SensorType }
  FILTER NOT EXISTS { ?entity skos:prefLabel ?label }
}
"""
        )
    )
    assert [str(row.entity) for row in unlabelled] == []


def test_every_method_has_a_metric_and_at_least_one_parameter(graph: Graph) -> None:
    """The two OWL restrictions state this; rdflib does not reason, so check it."""
    offenders = list(
        graph.query(
            PREFIXES
            + """
SELECT ?method WHERE {
  ?method a ?class . ?class rdfs:subClassOf* st:AnomalyMethod .
  FILTER NOT EXISTS { ?method st:appliesTo ?metric }
  FILTER NOT EXISTS { ?method st:hasParameter ?parameter }
}
"""
        )
    )
    assert [str(row.method) for row in offenders] == []


def test_the_owl_restrictions_are_in_the_schema(graph: Graph) -> None:
    assert graph.query(
        PREFIXES
        + """
ASK {
  st:AnomalyMethod rdfs:subClassOf ?r .
  ?r a owl:Restriction ;
     owl:onProperty st:appliesTo ;
     owl:someValuesFrom st:Metric .
}
"""
    ).askAnswer is True
    assert graph.query(
        PREFIXES
        + """
ASK {
  st:AnomalyMethod rdfs:subClassOf ?r .
  ?r a owl:Restriction ;
     owl:onProperty st:hasParameter ;
     owl:minCardinality ?n .
}
"""
    ).askAnswer is True


def test_a_device_hosts_one_sensor_per_metric(graph: Graph) -> None:
    sensors = sorted(
        str(row.sensor) for row in graph.query(
            PREFIXES + "SELECT ?sensor WHERE { st:DEV-001 sosa:hosts ?sensor }"
        )
    )
    assert len(sensors) == 3
    assert graph.query(
        PREFIXES
        + """
ASK {
  st:DEV-001 sosa:hosts ?s .
  ?s a st:VibrationSensor ; sosa:observes st:vibration .
}
"""
    ).askAnswer is True


# ---------------------------------------------------------------------------
# Query 1: which methods apply to a metric
# ---------------------------------------------------------------------------


def test_methods_for_a_metric_returns_the_expected_rows(graph: Graph) -> None:
    rows = ontology.methods_for_metric(graph, "temperature")

    assert [(row["method"], row["family"]) for row in rows] == [
        ("iqr", "IQR method"),
        ("spike", "Spike method"),
        ("zscore", "Z-score method"),
    ]
    assumptions = {row["method"]: row["assumption"] for row in rows}
    assert "quantiles" in assumptions["iqr"].lower()
    assert "symmetric" in assumptions["zscore"].lower()
    assert "reference window" in assumptions["spike"].lower()


def test_all_three_methods_apply_to_all_three_metrics(graph: Graph) -> None:
    for metric in ("temperature", "vibration", "humidity"):
        assert len(ontology.methods_for_metric(graph, metric)) == 3


def test_an_unknown_metric_returns_no_rows_rather_than_raising(graph: Graph) -> None:
    assert ontology.methods_for_metric(graph, "pressure") == []


def test_the_class_hierarchy_is_load_bearing_for_query_one(graph: Graph) -> None:
    """Cut one rdfs:subClassOf and the method drops out of the answer."""
    cut = ontology.build_graph()
    cut.remove((ST.ZScoreMethod, RDFS.subClassOf, ST.SeriesDistributionMethod))

    methods = [row["method"] for row in ontology.methods_for_metric(cut, "temperature")]

    assert "zscore" not in methods
    assert methods == ["iqr", "spike"]
    # Its parameters are still there: only the classification changed.
    assert ontology.method_parameters(cut, "zscore")


# ---------------------------------------------------------------------------
# Query 2: what parameters a method takes, and their defaults
# ---------------------------------------------------------------------------


def test_parameters_for_the_spike_method(graph: Graph) -> None:
    assert ontology.method_parameters(graph, "spike") == [
        {
            "key": "min_prior_readings",
            "label": "minimum prior readings",
            "default": 3,
            "unit": "readings",
            "config_key": None,
        },
        {
            "key": "min_readings",
            "label": "minimum readings",
            "default": 10,
            "unit": "readings",
            "config_key": "IOT_MIN_READINGS_FOR_ANOMALY",
        },
        {
            "key": "spike_std_threshold",
            "label": "spike threshold",
            "default": 4.0,
            "unit": "device standard deviations",
            "config_key": "IOT_SPIKE_STD_THRESHOLD",
        },
        {
            "key": "spike_window",
            "label": "spike window",
            "default": 7,
            "unit": "readings",
            "config_key": "IOT_SPIKE_WINDOW",
        },
    ]


def test_parameters_for_the_zscore_and_iqr_methods(graph: Graph) -> None:
    zscore = {row["key"]: row["default"] for row in ontology.method_parameters(graph, "zscore")}
    iqr = {row["key"]: row["default"] for row in ontology.method_parameters(graph, "iqr")}

    assert zscore == {"min_readings": 10, "std_ddof": 0, "zscore_threshold": 3.0}
    assert iqr == {"iqr_multiplier": 1.5, "min_readings": 10}


def test_every_parameter_that_mirrors_a_config_setting_names_it(graph: Graph) -> None:
    """The graph says where each number comes from, so it can be checked."""
    for method in ("zscore", "iqr", "spike"):
        for row in ontology.method_parameters(graph, method):
            if row["key"] in {"std_ddof", "min_prior_readings"}:
                assert row["config_key"] is None, "fixed in code, not configurable"
            else:
                assert row["config_key"].startswith("IOT_")


def test_an_unknown_method_returns_no_parameters(graph: Graph) -> None:
    assert ontology.method_parameters(graph, "isolation-forest") == []


def test_the_graph_defaults_match_the_numbers_in_the_methods_doc(
    graph: Graph, project_root: Path
) -> None:
    """Two hand-written copies of the same numbers must not drift apart.

    docs/anomaly-methods.md is prose for the retrieval index; the graph is data
    for the tool. Both are hand-maintained, so a change to one alone has to
    fail here. The platform's config.py remains the source both copy.
    """
    text = (project_root / "docs" / "anomaly-methods.md").read_text(encoding="utf-8")
    zscore = {row["key"]: row["default"] for row in ontology.method_parameters(graph, "zscore")}
    iqr = {row["key"]: row["default"] for row in ontology.method_parameters(graph, "iqr")}
    spike = {row["key"]: row["default"] for row in ontology.method_parameters(graph, "spike")}

    assert "|z| > 3.0" in text and zscore["zscore_threshold"] == 3.0
    assert "Q1 - 1.5*IQR" in text and iqr["iqr_multiplier"] == 1.5
    assert "score > 4.0" in text and spike["spike_std_threshold"] == 4.0
    assert "previous 7 readings" in text and spike["spike_window"] == 7
    assert "fewer than ten readings" in text and spike["min_readings"] == 10

    # The minimum is derived rather than configured: app/services/anomaly.py
    # computes max(2, window // 2), which is 3 at the default window of 7. The
    # doc states the formula as well as the number, so a window change cannot
    # leave a stale value in the prose without failing here.
    assert "max(2, window // 2)" in text
    assert f"(min {spike['min_prior_readings']} available)" in text
    assert spike["min_prior_readings"] == max(2, spike["spike_window"] // 2)
    assert spike["min_prior_readings"] == 3


# ---------------------------------------------------------------------------
# Query 3: which devices carry which sensor type
# ---------------------------------------------------------------------------


def test_devices_and_their_sensor_types(graph: Graph) -> None:
    assert ontology.device_sensor_types(graph, "DEV-001") == [
        {"device": "DEV-001", "sensor_type": "Humidity sensor", "metric": "humidity"},
        {"device": "DEV-001", "sensor_type": "Temperature sensor", "metric": "temperature"},
        {"device": "DEV-001", "sensor_type": "Vibration sensor", "metric": "vibration"},
    ]


def test_the_sample_dataset_yields_fifteen_rows(graph: Graph) -> None:
    rows = ontology.device_sensor_types(graph)
    assert len(rows) == 15
    assert {row["device"] for row in rows} == set(ontology.DEFAULT_DEVICES)


def test_the_device_half_of_the_graph_comes_from_the_caller() -> None:
    """Nothing about the sample five is baked into the schema."""
    custom = ontology.build_graph(["DEV-042"])

    rows = ontology.device_sensor_types(custom)
    assert {row["device"] for row in rows} == {"DEV-042"}
    assert len(rows) == 3


def test_an_unknown_device_returns_no_rows(graph: Graph) -> None:
    assert ontology.device_sensor_types(graph, "DEV-404") == []


# ---------------------------------------------------------------------------
# The tool built on query 2
# ---------------------------------------------------------------------------


async def test_the_tool_returns_the_parameters_as_data() -> None:
    result = await tools.get_method_parameters("spike")

    assert result["ok"] is True
    assert result["data"]["method"] == "spike"
    assert [row["key"] for row in result["data"]["parameters"]] == [
        "min_prior_readings",
        "min_readings",
        "spike_std_threshold",
        "spike_window",
    ]


@pytest.mark.parametrize("spelling", ["zscore", "z-score", "Z-Score", " z_score "])
async def test_the_tool_accepts_the_spellings_a_human_types(spelling: str) -> None:
    result = await tools.get_method_parameters(spelling)

    assert result["ok"] is True
    assert result["data"]["method"] == "zscore"


async def test_the_tool_rejects_an_unknown_method_with_the_valid_ones() -> None:
    result = await tools.get_method_parameters("isolation-forest")

    assert result["ok"] is False
    assert result["error"]["code"] == "validation_error"
    assert result["error"]["retryable"] is False
    assert result["error"]["details"]["valid_methods"] == ["iqr", "spike", "zscore"]


def test_the_query_text_is_the_query_that_ran(graph: Graph) -> None:
    """QUERIES is the text the tool runs, so the write-up cannot drift from it."""
    rows = list(graph.query(queries.QUERIES["method_parameters"], initBindings={
        "methodKey": Literal("iqr")
    }))

    assert {str(row.parameterKey) for row in rows} == {"iqr_multiplier", "min_readings"}
