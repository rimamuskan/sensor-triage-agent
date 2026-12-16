"""Run the golden dataset from the command line.

    python -m scripts.run_golden            # stand-in model, in-process fake platform
    python -m scripts.run_golden --live     # real model and real platform from .env

Prints one line per case and exits non-zero if any case fails, so it works as a
build gate outside pytest. The stub run needs no key and no network; the live run
needs SENSOR_API_KEY and LLM_API_KEY, and skips the answer keywords because those
come from the fake platform's fixtures.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import httpx

from sensor_triage.agent.graph import build_default_retriever
from sensor_triage.agent.llm import OpenAICompatibleLLM
from sensor_triage.agent.nodes import AgentDeps
from sensor_triage.evals.golden import check_case, load_cases, run_case, summarise
from sensor_triage.evals.stub_model import KeywordRouterLLM
from sensor_triage.platform_client import RetryPolicy, SensorPlatformClient
from sensor_triage.rag.embeddings import HashingEmbedder
from sensor_triage.rag.store import RagIndex, build_from_project
# The in-process stand-in for the platform, so the stub run needs no service.
from tests.fake_platform import FaultPlan, create_app

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_KEY = "test-key"


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Only one flag: live or stand-in."""
    parser = argparse.ArgumentParser(description="Run the golden dataset.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="use the real model and the real platform from the environment",
    )
    return parser.parse_args(argv)


def stub_index() -> RagIndex:
    """The documentation index with the dependency-free embedder."""
    index = RagIndex.ephemeral(HashingEmbedder(), name="golden_cli")
    build_from_project(PROJECT_ROOT, HashingEmbedder(), index=index, max_tokens=300)
    return index


async def run_stub(cases) -> list[tuple[str, list[str]]]:
    """Every case against the fake platform and the keyword stand-in."""
    faults = FaultPlan()
    app = create_app(api_key=TEST_KEY, faults=faults)
    index = stub_index()
    results: list[tuple[str, list[str]]] = []
    for case in cases:
        faults.fail_times = 99 if case.platform == "unavailable" else 0
        api_key = "wrong-key" if case.platform == "bad_key" else TEST_KEY
        client = SensorPlatformClient(
            "http://platform.test",
            api_key,
            retry_policy=RetryPolicy(max_retries=0),
            transport=httpx.ASGITransport(app=app),
        )
        async with client:
            state = await run_case(
                case,
                AgentDeps(llm=KeywordRouterLLM(), client=client, retriever=index),
            )
        results.append((case.id, check_case(case, state)))
    return results


async def run_live(cases) -> list[tuple[str, list[str]]]:
    """Every case against the real platform and the real model."""
    results: list[tuple[str, list[str]]] = []
    async with SensorPlatformClient.from_settings() as client, OpenAICompatibleLLM.from_settings() as llm:
        deps = AgentDeps(llm=llm, client=client, retriever=build_default_retriever())
        for case in cases:
            state = await run_case(case, deps)
            results.append((case.id, check_case(case, state, check_keywords=False)))
    return results


def main(argv: list[str]) -> int:
    """Run every case, print a line each, and exit non-zero on any failure."""
    args = parse_args(argv)
    cases = load_cases()
    runner = run_live if args.live else run_stub
    mode = "live" if args.live else "stand-in model"
    print(f"running {len(cases)} golden cases ({mode})\n")

    results = asyncio.run(runner(cases))
    for case_id, failures in results:
        print(("PASS " if not failures else "FAIL ") + case_id)
        for failure in failures:
            print(f"     {failure}")

    report = summarise(results)
    print(f"\n{report['passed']}/{report['total']} passed")
    if args.live:
        print("answer keywords were skipped in live mode: they come from the fake fixtures")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
