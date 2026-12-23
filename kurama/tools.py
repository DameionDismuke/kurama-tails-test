
from .data import SHINOBI


def find_shinobi(skill: str) -> dict:
    """Find available shinobi with a specified skill.

    Args:
        skill: The skill required for the mission.
    """

    normalized_skill = skill.strip().lower()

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

    
