from .mission_state import MissionState
from .mission_store import MissionStore
from .tools import normalize_skill


def calculate_relevance(
    requested: set[str],
    historical: set[str]
) -> float:

    union = requested | historical

    if not union:
        return 0.0

    intersection = requested & historical

    return len(intersection) / len(union)


def summarize_mission(
    mission: MissionState,
    score: float
) -> dict:

    return {
        "mission_id": mission.mission_id,
        "objective": mission.objective[:160],
        "status": mission.status,
        "required_skills": mission.squad.required_skills,
        "covered_skills": mission.squad.covered_skills,
        "missing_skills": mission.squad.missing_skills,
        "selected_shinobi": [
            ninja.name
            for ninja in mission.squad.selected_squad
        ],
        "validation_passed": (
            mission.squad.validation_passed
        ),
        "historical_strategy_excerpt": (
            mission.strategy or ""
        )[:240],
        "relevance_score": round(score, 3)
    }


def retrieve_relevant_missions(
    required_skills: list[str],
    store: MissionStore,
    limit: int = 3
) -> list[dict]:

    if not 1 <= limit <= 3:
        raise ValueError(
            "Memory limit must be between 1 and 3."
        )

    requested = {
        normalize_skill(skill)
        for skill in required_skills
    }

    candidates = store.recent(limit=50)

    ranked = []

    for mission in candidates:

        historical = set(
            mission.squad.required_skills
        )

        score = calculate_relevance(
            requested,
            historical
        )

        if score > 0:
            ranked.append((score, mission))

    ranked.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        summarize_mission(mission, score)
        for score, mission in ranked[:limit]
    ]
