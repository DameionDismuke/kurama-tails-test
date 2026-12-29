import asyncio
import json

from time import perf_counter
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator
)


MAX_STEPS = 6
MAX_RESULT_CHARS = 32000

ALLOWED_TOOLS = frozenset({
    "find_shinobi",
    "get_available_shinobi",
    "build_squad",
    "search_knowledge"
})


VariableName = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-zA-Z_][a-zA-Z0-9_]{0,39}$"
    )
]


class Condition(BaseModel):

    model_config = ConfigDict(extra="forbid")

    variable: VariableName
    field: VariableName
    equals: bool = Field(default=True, strict=True)


class ToolStep(BaseModel):

    model_config = ConfigDict(extra="forbid")

    tool: Literal[
        "find_shinobi",
        "get_available_shinobi",
        "build_squad",
        "search_knowledge"
    ]

    arguments: dict[str, Any]

    save_as: VariableName

    when: Condition | None = None


class ToolProgram(BaseModel):

    model_config = ConfigDict(extra="forbid")

    steps: list[ToolStep] = Field(
        min_length=1,
        max_length=MAX_STEPS
    )

    output: list[VariableName] = Field(
        min_length=1,
        max_length=MAX_STEPS
    )

    @model_validator(mode="after")
    def validate_references(self):

        defined = set()

        for step in self.steps:

            if step.save_as in defined:
                raise ValueError(
                    "Duplicate variable name: "
                    + step.save_as
                )

            if step.when is not None:

                if step.when.variable not in defined:

                    raise ValueError(
                        "Condition references an "
                        "undefined variable."
                    )

            defined.add(step.save_as)

        if not set(self.output).issubset(defined):

            raise ValueError(
                "Output references an undefined variable."
            )

        return self

async def execute_program(
    program: ToolProgram,
    session
) -> dict:

    # Revalidate before executing anything.
    program = ToolProgram.model_validate(
        program.model_dump()
    )

    started = perf_counter()

    variables = {}
    trace = []
    tool_calls = 0

    async with asyncio.timeout(90):

        discovered = await session.list_tools()

        available = {
            tool.name
            for tool in discovered.tools
        }

        # Check all permissions before execution.
        for step in program.steps:

            if step.tool not in ALLOWED_TOOLS:
                raise PermissionError(
                    "Tool is not permitted."
                )

            if step.tool not in available:
                raise ValueError(
                    f"Tool unavailable: {step.tool}"
                )

        for step in program.steps:

            if step.when is not None:

                condition = step.when

                previous = variables.get(
                    condition.variable
                )

                if previous is None:

                    trace.append({
                        "tool": step.tool,
                        "status": "skipped",
                        "reason": "dependency_skipped"
                    })

                    continue

                value = previous.get(
                    condition.field
                )

                if type(value) is not bool:

                    raise ValueError(
                        "Condition field must "
                        "contain a Boolean."
                    )

                if value != condition.equals:

                    trace.append({
                        "tool": step.tool,
                        "status": "skipped",
                        "reason": "condition_not_met"
                    })

                    continue

            if tool_calls >= MAX_STEPS:

                raise RuntimeError(
                    "Tool call budget exceeded."
                )

            result = await session.call_tool(
                step.tool,
                arguments=step.arguments
            )

            tool_calls += 1

            if result.is_error:

                raise RuntimeError(
                    f"MCP tool failed: {step.tool}"
                )

            data = result.structured_content

            if not isinstance(data, dict):

                raise ValueError(
                    "Expected structured MCP result."
                )

            if len(json.dumps(data)) > MAX_RESULT_CHARS:

                raise ValueError(
                    "Tool result exceeds size budget."
                )

            variables[step.save_as] = data

            trace.append({
                "tool": step.tool,
                "status": "completed",
                "variable": step.save_as
            })

    return {
        "status": "completed",
        "output": {
            name: variables[name]
            for name in program.output
            if name in variables
        },
        "execution_trace": trace,
        "tool_calls": tool_calls,
        "execution_time_seconds": round(
            perf_counter() - started,
            3
        )
    }
