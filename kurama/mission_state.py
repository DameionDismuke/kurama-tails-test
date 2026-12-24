from datetime import datetime, timezone
from uuid import uuid4
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    ConfigDict
)


NonEmptyString = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1
    )
]


class MissionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    objective: NonEmptyString

    required_skills: list[NonEmptyString] = Field(
        min_length=1
    )

    squad_size: int = Field(default=3, ge=1)


class Shinobi(BaseModel):

    name: str
    skills: list[str]
    available: bool


class SquadResult(BaseModel):

    status: Literal["success"]

    selected_squad: list[Shinobi]

    requested_size: int
    actual_size: int

    required_skills: list[str]
    covered_skills: list[str]
    missing_skills: list[str]

    validation_passed: bool


class MissionState(BaseModel):

    memory_references: list[str] = Field(
        default_factory=list
    )

    knowledge_references: list[str] = Field(
        default_factory=list
    )

    model_config = ConfigDict(
        validate_assignment=True
    )

    mission_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(
            timezone.utc
        )
    )

    objective: str

    squad: SquadResult

    strategy: str | None = None

    status: Literal[
        "needs_review",
        "planning_completed",
        "analysis_unavailable"
    ] = "needs_review"

    execution_trace: list[str] = Field(
        default_factory=list
    )

    execution_time_seconds: float = Field(
        default=0.0,
        ge=0
    )
