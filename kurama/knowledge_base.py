import json
import re

from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl
)

from .memory import calculate_relevance
from .tools import normalize_skill


ARCHIVE_PATH = (
    Path(__file__).parent
    / "knowledge"
    / "canonical_missions.json"
)


class CanonicalMission(BaseModel):

    model_config = ConfigDict(extra="forbid")

    mission_id: str
    title: str
    series: str
    era: str

    source_type: Literal["canonical"]

    objective: str
    participants: list[str]
    outcome: str

    retrieval_tags: list[str]
    keywords: list[str]
    lessons_inferred: list[str]

    source_urls: list[HttpUrl] = Field(
        min_length=1
    )


def load_canonical_missions(
    path: Path = ARCHIVE_PATH
) -> list[CanonicalMission]:

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        records = json.load(file)

    missions = [
        CanonicalMission.model_validate(record)
        for record in records
    ]

    mission_ids = [
        mission.mission_id
        for mission in missions
    ]

    if len(mission_ids) != len(set(mission_ids)):

        raise ValueError(
            "Duplicate canonical mission IDs."
        )

    return missions


def tokenize(text: str) -> set[str]:

    return set(
        re.findall(r"[a-z0-9]+", text.lower())
    )


def retrieve_canonical_missions(
    objective: str,
    required_skills: list[str],
    limit: int = 3
) -> list[dict]:

    if not 1 <= limit <= 3:
        raise ValueError(
            "Limit must be between 1 and 3."
        )

    requested = {
        normalize_skill(skill)
        for skill in required_skills
    }

    query_words = tokenize(objective)

    ranked = []

    for mission in load_canonical_missions():

        historical = {
            normalize_skill(skill)
            for skill in mission.retrieval_tags
        }

        skill_score = calculate_relevance(
            requested,
            historical
        )

        keywords = tokenize(
            " ".join(mission.keywords)
        )

        keyword_score = (
            len(query_words & keywords)
            / max(len(keywords), 1)
        )

        relevance_score = (
            0.7 * skill_score
            + 0.3 * keyword_score
        )

        if relevance_score > 0:

            record = mission.model_dump(
                mode="json"
            )

            record["skill_score"] = round(
                skill_score, 3
            )

            record["keyword_score"] = round(
                keyword_score, 3
            )

            record["relevance_score"] = round(
                relevance_score, 3
            )

            ranked.append(
                (relevance_score, record)
            )

    ranked.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        record
        for _, record in ranked[:limit]
    ]
