import asyncio
import os

from typing import Any, Literal

from .tools import (
    find_shinobi as find_personnel,
    get_available_shinobi as available_personnel,
    build_squad as optimize_squad
)

from .knowledge_base import retrieve_canonical_missions
from .vector_search import retrieve_semantic_missions
from .hybrid_search import retrieve_hybrid_missions

from .memory import retrieve_relevant_missions
from .mission_store import MissionStore
from .mission_state import MissionState
from .mission_workflow import plan_mission as execute_mission


def get_store() -> MissionStore:

    return MissionStore(
        os.getenv(
            "KURAMA_MISSION_DB",
            ".adk/missions.db"
        )
    )


def register_tools(server):

    @server.tool()
    def find_shinobi(
        skill: str
    ) -> dict[str, Any]:
        """Find available shinobi with a required skill."""

        return find_personnel(skill)

    @server.tool()
    def get_available_shinobi() -> dict[str, Any]:
        """Retrieve all currently available shinobi."""

        return available_personnel()

    @server.tool()
    def build_squad(
        required_skills: list[str],
        squad_size: int = 3
    ) -> dict[str, Any]:
        """Optimize squad composition and validate skill coverage."""

        return optimize_squad(
            required_skills,
            squad_size
        )

    @server.tool()
    def search_knowledge(
        objective: str,
        required_skills: list[str],
        mode: Literal[
            "lexical",
            "semantic",
            "hybrid"
        ] = "lexical",
        limit: int = 2
    ) -> dict[str, Any]:
        """Search canonical mission archives using a retrieval mode."""

        retrievers = {
            "lexical": retrieve_canonical_missions,
            "semantic": retrieve_semantic_missions,
            "hybrid": retrieve_hybrid_missions
        }

        records = retrievers[mode](
            objective,
            required_skills,
            limit=limit
        )

        return {
            "mode": mode,
            "count": len(records),
            "missions": records
        }

    @server.tool()
    def search_mission_history(
        required_skills: list[str],
        limit: int = 3
    ) -> dict[str, Any]:
        """Retrieve relevant previous mission plans."""

        records = retrieve_relevant_missions(
            required_skills,
            get_store(),
            limit=limit
        )

        return {
            "count": len(records),
            "missions": records
        }

    @server.tool()
    def get_mission(
        mission_id: str
    ) -> dict[str, Any]:
        """Retrieve a previously saved mission by ID."""

        mission = get_store().get(mission_id)

        return {
            "found": mission is not None,
            "mission": (
                mission.model_dump(mode="json")
                if mission is not None
                else None
            )
        }

    @server.tool()
    async def plan_mission(
        objective: str,
        required_skills: list[str],
        squad_size: int = 3,
        mode: Literal[
            "none",
            "lexical",
            "semantic",
            "hybrid"
        ] = "lexical",
        use_memory: bool = False,
        save: bool = False
    ) -> dict[str, Any]:
        """Execute controlled mission planning with optional memory and RAG."""

        store = (
            get_store()
            if use_memory or save
            else None
        )

        result = await execute_mission(
            objective,
            required_skills,
            squad_size,
            memory_store=(
                store if use_memory else None
            ),
            use_knowledge=mode == "lexical",
            use_semantic=mode == "semantic",
            use_hybrid=mode == "hybrid"
        )

        if save:

            await asyncio.to_thread(
                store.save,
                MissionState.model_validate(result)
            )

        return result
