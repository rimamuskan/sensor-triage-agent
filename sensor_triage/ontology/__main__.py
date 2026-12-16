"""Ask the ontology a question from the command line.

    python -m sensor_triage.ontology                      # what is in the graph
    python -m sensor_triage.ontology --metric vibration    # which methods apply
    python -m sensor_triage.ontology --method spike        # parameters and defaults
    python -m sensor_triage.ontology --devices             # device -> sensor types
    python -m sensor_triage.ontology --devices DEV-002
    python -m sensor_triage.ontology --turtle /tmp/graph.ttl

Same code the MCP tool uses, so what you see here is what the agent gets.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Sequence

from rdflib.namespace import RDF

from sensor_triage.ontology import (
    default_graph,
    device_sensor_types,
    method_keys,
    method_parameters,
    methods_for_metric,
    normalise_method,
)
from sensor_triage.ontology.queries import PREFIXES
from sensor_triage.ontology.vocab import ST


def _print_rows(rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        print("(no rows)")
        return
    columns = list(rows[0])
    widths = {
        column: max(len(column), *(len(str(row[column])) for row in rows))
        for column in columns
    }
    print("  ".join(column.ljust(widths[column]) for column in columns))
    for row in rows:
        print("  ".join(str(row[column]).ljust(widths[column]) for column in columns))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sensor_triage.ontology",
        description="Query the sensor-triage ontology.",
    )
    parser.add_argument("--metric", help="methods that apply to this metric")
    parser.add_argument("--method", help="parameters this anomaly method takes")
    parser.add_argument(
        "--devices",
        nargs="?",
        const="",
        metavar="DEVICE_ID",
        help="devices and their sensor types, optionally for one device",
    )
    parser.add_argument("--turtle", metavar="PATH", help="write the graph as Turtle")
    args = parser.parse_args(argv)

    graph = default_graph()

    if args.turtle:
        with open(args.turtle, "w", encoding="utf-8") as handle:
            handle.write(graph.serialize(format="turtle"))
        print(f"{len(graph)} triples written to {args.turtle}")
        return 0

    if args.metric:
        _print_rows(methods_for_metric(graph, args.metric))
        return 0

    if args.method:
        method = normalise_method(args.method)
        if method is None:
            print(f"unknown method {args.method!r}; try zscore, iqr or spike")
            return 2
        _print_rows(method_parameters(graph, method))
        return 0

    if args.devices is not None:
        _print_rows(device_sensor_types(graph, args.devices or None))
        return 0

    def short(uri: Any) -> str:
        return str(uri).rsplit("#", 1)[-1]

    devices = sorted(short(uri) for uri in graph.subjects(RDF.type, ST.Device))
    sensor_types = sorted(
        short(row[0])
        for row in graph.query(
            PREFIXES + "SELECT DISTINCT ?c WHERE { ?c rdfs:subClassOf* st:SensorType }"
        )
        if short(row[0]) != "SensorType"
    )
    print(f"triples: {len(graph)}")
    print(f"methods: {', '.join(method_keys(graph)) or '(none)'}")
    print(f"devices: {', '.join(devices) or '(none)'}")
    print(f"sensor types: {', '.join(sensor_types) or '(none)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
