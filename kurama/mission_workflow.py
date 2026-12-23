import asyncio
import argparse
import json

from time import perf_counter

from google.adk.runners import InMemoryRunner
from google.genai import types

from .tools import build_squad
from .specialists.strategy_agent import strategy_agent
from .mission_state import MissionRequest, MissionState
from .mission_store import MissionStore
from pydantic import ValidationError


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

    request = MissionRequest(
        objective=objective,
        required_skills=required_skills,
        squad_size=squad_size
    )

    squad_result = build_squad(
        request.required_skills,
        request.squad_size
    )

    state = MissionState(
        objective=request.objective,
        squad=squad_result,
        execution_trace=[
            "mission_received",
            "squad_selection_completed"
        ]
    )

    if not state.squad.validation_passed:

        state.execution_trace.append(
            "validation_failed"
        )

        state.execution_trace.append(
            "strategy_skipped"
        )

    else:

        state.execution_trace.append(
            "validation_passed"
        )

        state.execution_trace.append(
            "strategy_started"
        )

        strategy = await analyze_strategy(
            state.objective,
            state.squad.model_dump()
        )

        if strategy.strip():

            state.strategy = strategy
            state.status = "planning_completed"

            state.execution_trace.append(
                "strategy_completed"
            )

        else:

            state.status = "analysis_unavailable"

            state.execution_trace.append(
                "strategy_empty_response"
            )

    state.execution_time_seconds = round(
        perf_counter() - start_time,
        3
    )

    return state.model_dump(mode="json")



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

    parser.add_argument(
    "--save",
    action="store_true",
    help="Save mission to persistent history"
)

    
    args = parser.parse_args()

    try:

        result = await plan_mission(
            args.objective,
            args.skills,
            args.size
        )

    except ValidationError as error:

        parser.error(str(error))

    if args.save:

        store = MissionStore()

        store.save(
            MissionState.model_validate(result)
        )

    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    asyncio.run(main())

