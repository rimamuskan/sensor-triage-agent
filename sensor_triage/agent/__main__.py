"""Ask the agent one question from the command line.

    SENSOR_API_KEY=... LLM_API_KEY=... python -m sensor_triage.agent \
        "which devices have temperature anomalies?"

Prints the answer, then the trace so the path through the graph is visible.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from sensor_triage.agent.graph import answer_question


def parse_args(argv: list[str]) -> argparse.Namespace:
    """One positional question, plus an optional --trace flag."""
    parser = argparse.ArgumentParser(description="Ask the sensor triage agent one question.")
    parser.add_argument("question", help="the question to ask")
    parser.add_argument(
        "--trace", action="store_true", help="print each node's step after the answer"
    )
    return parser.parse_args(argv)


async def main(argv: list[str]) -> int:
    """Run one question and print the result."""
    args = parse_args(argv)
    state = await answer_question(args.question)
    print(f"status: {state.status}")
    print(f"answer: {state.answer}")
    if args.trace:
        for line in state.trace:
            print(f"  {line}")
    return 0 if state.status == "answered" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
