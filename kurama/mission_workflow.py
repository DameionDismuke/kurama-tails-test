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
from .memory import retrieve_relevant_missions
from .knowledge_base import retrieve_canonical_missions
from .vector_search import retrieve_semantic_missions
from .hybrid_search import retrieve_hybrid_missions
from pydantic import ValidationError


async def analyze_strategy(
    objective: str,
    squad_result: dict,
    memory_context: list[dict] | None = None,
    canonical_context: list[dict] | None = None
) -> str:

    runner = InMemoryRunner(
        agent=strategy_agent,
        app_name="kurama"
    )

    user_id = "hokage"

    prompt = json.dumps({
        "mission_objective": objective,
        "verified_squad": squad_result,
        "historical_context": memory_context or [],
        "canonical_context": canonical_context or []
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
    squad_size: int = 3,
    *,
    memory_store: MissionStore | None = None,
    use_knowledge: bool = False,
    use_semantic: bool = False,
    use_hybrid: bool = False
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

        memory_context = []

        if memory_store is not None:

            memory_context = retrieve_relevant_missions(
                request.required_skills,
                memory_store
            )

            state.memory_references = [
                memory["mission_id"]
                for memory in memory_context
            ]

            state.execution_trace.append(
                "memory_lookup_completed"
            )

        
        strategy_kwargs = {}

        if memory_store is not None:

            strategy_kwargs["memory_context"] = (
                memory_context
            )
    
        
        if use_knowledge or use_semantic or use_hybrid:

            if use_hybrid:

                canonical_context = (
                    await asyncio.to_thread(
                        retrieve_hybrid_missions,
                        request.objective,
                        request.required_skills,
                        limit=2
                    )
                )

                state.execution_trace.append(
                    "hybrid_lookup_completed"
                )

            elif use_semantic:

                canonical_context = (
                    await asyncio.to_thread(
                        retrieve_semantic_missions,
                        request.objective,
                        request.required_skills,
                        limit=2
                    )
                )

                state.execution_trace.append(
                    "semantic_lookup_completed"
                )

            else:

                canonical_context = (
                    retrieve_canonical_missions(
                        request.objective,
                        request.required_skills
                    )
                )

            state.knowledge_references = [
                record["mission_id"]
                for record in canonical_context
            ]

            state.execution_trace.append(
                "knowledge_lookup_completed"
            )

            strategy_kwargs["canonical_context"] = (
                canonical_context
            )

        state.execution_trace.append(
            "strategy_started"
        )

        strategy = await analyze_strategy(
            state.objective,
            state.squad.model_dump(),
            **strategy_kwargs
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

    parser.add_argument(
        "--hybrid",
        action="store_true",
        help="Use combined lexical and semantic retrieval"
    )

    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Use local embedding-based retrieval"
    )

    parser.add_argument(
        "--knowledge",
        action="store_true",
        help="Retrieve canonical Naruto missions"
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
    
    parser.add_argument(
    "--memory",
    action="store_true",
    help="Retrieve relevant historical missions"
    )
    
    
    args = parser.parse_args()

    store = (
        MissionStore()
        if args.memory or args.save
        else None
    )

    try:

        result = await plan_mission(
            args.objective,
            args.skills,
            args.size,
            memory_store=(
                store if args.memory else None
            ),
            use_knowledge=args.knowledge,
            use_semantic=args.semantic,
            use_hybrid=args.hybrid
        )

    except ValidationError as error:

        parser.error(str(error))

    if args.save:

        store.save(
            MissionState.model_validate(result)
        )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

