import asyncio
import argparse
import json

from time import perf_counter

from google.adk.runners import InMemoryRunner
from google.genai import types

from .tools import build_squad
from .specialists.strategy_agent import strategy_agent


async def analyze_strategy(
    objective: str,
    squad_result: dict
) -> str:

    runner = InMemoryRunner(
        agent=strategy_agent,
        app_name="kurama"
    )

    user_id = "hokage"

    prompt = json.dumps({
        "mission_objective": objective,
        "verified_squad": squad_result
    })

    message = types.Content(
        role="user",
        parts=[types.Part(text=prompt)]
    )

    final_response = ""

    async with runner:

        session = await runner.session_service.create_session(
            app_name="kurama",
            user_id=user_id
        )

        async for event in runner.run_async(
            user_id=user_id,
            session_id=session.id,
            new_message=message
        ):

            if event.is_final_response() and event.content:
                text = "".join(
                    part.text or ""
                    for part in event.content.parts or []
                    if not part.thought
                )

                if text.strip():
                    final_response = text

    return final_response


async def plan_mission(
    objective: str,
    required_skills: list[str],
    squad_size: int = 3
) -> dict:

    start_time = perf_counter()

    trace = ["mission_received"]

    squad_result = build_squad(
        required_skills,
        squad_size
    )

    trace.append("squad_selection_completed")

    result = {
        "objective": objective,
        "squad": squad_result,
        "strategy": None,
        "status": "needs_review",
        "execution_trace": trace
    }

    if not squad_result.get("validation_passed", False):

        trace.append("validation_failed")
        trace.append("strategy_skipped")

    else:

        trace.append("validation_passed")
        trace.append("strategy_started")

        strategy = await analyze_strategy(
            objective,
            squad_result
        )

        if strategy.strip():

            result["strategy"] = strategy
            result["status"] = "planning_completed"

            trace.append("strategy_completed")

        else:

            result["status"] = "analysis_unavailable"

            trace.append("strategy_empty_response")

    result["execution_time_seconds"] = round(
        perf_counter() - start_time,
        3
    )

    return result


async def main():

    parser = argparse.ArgumentParser(
        description="KURAMA Mission Planner"
    )

    parser.add_argument("--objective", required=True)

    parser.add_argument(
        "--skills",
        nargs="+",
        required=True
    )

    parser.add_argument(
        "--size",
        type=int,
        default=3
    )

    args = parser.parse_args()

    result = await plan_mission(
        args.objective,
        args.skills,
        args.size
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

