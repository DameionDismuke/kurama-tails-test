import argparse
import subprocess
import sys

from kurama.tools import build_squad


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def test_squad():

    result = build_squad(
        required_skills=[
            "medical",
            "stealth",
            "strategy"
        ],
        squad_size=3
    )

    require(
        result["validation_passed"],
        "Squad validation failed"
    )

    require(
        result["actual_size"] == 3,
        "Incorrect squad size"
    )

    print("PASS: Deterministic squad selection")


def test_mcp():

    result = subprocess.run(
        [
            sys.executable,
            "mcp_client.py",
            "--list"
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=60
    )

    for tool in [
        "build_squad",
        "search_knowledge",
        "plan_mission"
    ]:

        require(
            f"- {tool}" in result.stdout.splitlines(),
            f"Missing MCP tool: {tool}"
        )

    print("PASS: MCP tool discovery")


def test_live_generation():

    from kurama.grounded_generation import (
        run_grounded
    )

    result = run_grounded(
        "Was the Sasuke Retrieval Mission successful?",
        ["strategy"],
        mode="lexical",
        k=2,
        use_judge=True
    )

    require(
        result["status"] == "answered",
        "Grounded generation did not answer"
    )

    require(
        "CANON-002" in result["citations"],
        "Expected canonical citation missing"
    )

    judge = result.get("judge") or {}

    require(
        judge.get("relevant") is True,
        "Judge rejected relevance"
    )

    require(
        judge.get("sufficient") is True,
        "Judge rejected sufficiency"
    )

    print("PASS: Live grounded generation")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true"
    )

    args = parser.parse_args()

    test_squad()
    test_mcp()

    if args.live:
        test_live_generation()

    print("\nKURAMA SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
