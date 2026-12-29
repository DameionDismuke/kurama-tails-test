from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints
)


ALLOWED_TOOLS = frozenset({
    "find_shinobi",
    "get_available_shinobi",
    "build_squad",
    "search_knowledge"
})


TOOL_PROFILES = {
    "default": ALLOWED_TOOLS,

    "roster": frozenset({
        "find_shinobi",
        "get_available_shinobi",
        "build_squad"
    }),

    "history": ALLOWED_TOOLS | frozenset({
        "search_mission_history",
        "get_mission"
    })
}


MAX_ARGUMENT_CHARS = 8000
MAX_TOTAL_RESULT_CHARS = 64000


Skill = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=80
    )
]

Skills = Annotated[
    list[Skill],
    Field(min_length=1, max_length=12)
]


class StrictArguments(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )


class FindShinobiArgs(StrictArguments):

    skill: Skill


class AvailableShinobiArgs(StrictArguments):

    pass


class BuildSquadArgs(StrictArguments):

    required_skills: Skills

    squad_size: int = Field(
        default=3,
        ge=1,
        le=12
    )


class SearchKnowledgeArgs(StrictArguments):

    objective: str = Field(
        min_length=1,
        max_length=2000
    )

    required_skills: Skills

    mode: Literal[
        "lexical",
        "semantic",
        "hybrid"
    ] = "lexical"

    limit: int = Field(
        default=2,
        ge=1,
        le=3
    )


class SearchHistoryArgs(StrictArguments):

    required_skills: Skills

    limit: int = Field(
        default=3,
        ge=1,
        le=3
    )


class GetMissionArgs(StrictArguments):

    mission_id: str = Field(
        min_length=1,
        max_length=128
    )


ARGUMENT_SCHEMAS = {
    "find_shinobi": FindShinobiArgs,

    "get_available_shinobi": AvailableShinobiArgs,

    "build_squad": BuildSquadArgs,

    "search_knowledge": SearchKnowledgeArgs,

    "search_mission_history": SearchHistoryArgs,

    "get_mission": GetMissionArgs
}


def get_allowed_tools(
    profile: str
) -> frozenset:

    if profile not in TOOL_PROFILES:

        raise PermissionError(
            f"Unknown permission profile: {profile}"
        )

    return TOOL_PROFILES[profile]


def validate_arguments(
    tool: str,
    arguments: dict
) -> dict:

    if tool not in ARGUMENT_SCHEMAS:

        raise PermissionError(
            f"No argument policy for {tool}"
        )

    validated = ARGUMENT_SCHEMAS[
        tool
    ].model_validate(arguments)

    return validated.model_dump(
        exclude_unset=True
    )
