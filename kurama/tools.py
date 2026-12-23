from .data import SHINOBI
from itertools import combinations

SKILL_ALIASES = {
    "medical support": "medical",
    "medic": "medical",
    "healing": "medical",
    "recon": "reconnaissance",
    "scouting": "reconnaissance",
    "tactics": "strategy",
    "strategic planning": "strategy"
}


def normalize_skill(skill: str) -> str:
    normalized = skill.strip().lower()

    return SKILL_ALIASES.get(
        normalized,
        normalized
    )

def find_shinobi(skill: str) -> dict:
    """Find available shinobi with a specified skill.

    Args:
        skill: The skill required for the mission.
    """

    normalized_skill = normalize_skill(skill)

    matches = [
        ninja for ninja in SHINOBI
        if ninja["available"]
        and normalized_skill in ninja["skills"]
    ]

    return {
        "status": "success",
        "skill": normalized_skill,
        "count": len(matches),
        "shinobi": matches
    }


def get_available_shinobi() -> dict:
    """Return all shinobi available for deployment.
    """

    matches = [
        ninja for ninja in SHINOBI
        if ninja["available"]
    ]

    return {
        "status": "success",
        "count": len(matches),
        "shinobi": matches
    }


def build_squad(
    required_skills: list[str],
    squad_size: int = 3
) -> dict:
    """Build a squad that maximizes required skill coverage.

    Args:
        required_skills: Skills needed for the mission.
        squad_size: Number of requested squad members.
    """

    if squad_size < 1:
        return {
            "status": "invalid_request",
            "message": "Squad size must be positive."
        }

    required = {
        normalize_skill(skill)
        for skill in required_skills
    }

    available = get_available_shinobi()["shinobi"]

    actual_size = min(squad_size, len(available))

    best_squad = []
    best_coverage = set()
    best_score = -1

    for squad in combinations(available, actual_size):

        covered = {
            skill
            for ninja in squad
            for skill in ninja["skills"]
        }

        matched = required.intersection(covered)

        if len(matched) > best_score:
            best_squad = list(squad)
            best_coverage = matched
            best_score = len(matched)

    missing = required - best_coverage

    return {
        "status": "success",
        "selected_squad": best_squad,
        "requested_size": squad_size,
        "actual_size": len(best_squad),
        "required_skills": sorted(required),
        "covered_skills": sorted(best_coverage),
        "missing_skills": sorted(missing),
        "validation_passed": (
            not missing
            and len(best_squad) == squad_size
        )
    }

    
