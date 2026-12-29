import asyncio
import json
import re

from .ptc_policy import (
    ALLOWED_TOOLS,
    MAX_ARGUMENT_CHARS,
    MAX_TOTAL_RESULT_CHARS,
    get_allowed_tools,
    validate_arguments
)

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


REFERENCE_PATTERN = re.compile(
    r"[a-zA-Z_][a-zA-Z0-9_]{0,39}"
    r"(?:\.(?:[a-zA-Z_][a-zA-Z0-9_]{0,39}"
    r"|[0-9]{1,4})){1,7}"
)


def reference_path(value):

    if not isinstance(value, dict):
        return None

    if "$ref" not in value:
        return None

    path = value["$ref"]

    if (
        set(value) != {"$ref"}
        or not isinstance(path, str)
        or len(path) > 160
        or not REFERENCE_PATTERN.fullmatch(path)
    ):

        raise ValueError(
            "Invalid runtime reference."
        )

    return path.split(".")


def resolve_reference(
    path: list[str],
    variables: dict
):

    root = path[0]

    if root not in variables:

        raise ValueError(
            f"Runtime variable unavailable: {root}"
        )

    current = variables[root]

    for part in path[1:]:

        if isinstance(current, dict):

            if part not in current:

                raise ValueError(
                    f"Reference field not found: {part}"
                )

            current = current[part]

        elif isinstance(current, list):

            if not part.isdigit():

                raise ValueError(
                    "List reference requires an index."
                )

            index = int(part)

            if index >= len(current):

                raise ValueError(
                    "Reference index out of range."
                )

            current = current[index]

        else:

            raise ValueError(
                "Cannot traverse a scalar value."
            )

    return current


def resolve_arguments(
    arguments: dict,
    variables: dict
) -> dict:

    resolved = {}

    for name, value in arguments.items():

        path = reference_path(value)

        if path is None:

            resolved[name] = value

        else:

            resolved[name] = resolve_reference(
                path,
                variables
            )

    return resolved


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
        "search_knowledge",
        "search_mission_history",
        "get_mission"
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

            for value in step.arguments.values():

                path = reference_path(value)

                if path is not None:

                    if path[0] not in defined:

                        raise ValueError(
                            "Argument references an "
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
    session,
    *,
    profile: str = "default"
) -> dict:

    program = ToolProgram.model_validate(
        program.model_dump()
    )

    allowed_tools = get_allowed_tools(profile)

    started = perf_counter()

    variables = {}
    trace = []
    tool_calls = 0
    total_result_chars = 0

    async with asyncio.timeout(90):

        discovered = await session.list_tools()

        available = {
            tool.name
            for tool in discovered.tools
        }

        # Phase 1: Pre-execution validation

        for step in program.steps:

            if step.tool not in allowed_tools:

                raise PermissionError(
                    f"Tool denied by {profile} profile: "
                    f"{step.tool}"
                )

            if step.tool not in available:

                raise ValueError(
                    f"Tool unavailable: {step.tool}"
                )

            if (
                len(json.dumps(step.arguments))
                > MAX_ARGUMENT_CHARS
            ):

                raise ValueError(
                    "Program arguments exceed size budget."
                )

            if not any(
                reference_path(value) is not None
                for value in step.arguments.values()
            ):

                validate_arguments(
                    step.tool,
                    step.arguments
                )

        # Phase 2: Controlled execution

        for step in program.steps:

            # Evaluate conditional instructions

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

            # Enforce execution budget

            if tool_calls >= MAX_STEPS:

                raise RuntimeError(
                    "Tool call budget exceeded."
                )

            # Resolve runtime references

            resolved_arguments = resolve_arguments(
                step.arguments,
                variables
            )

            if (
                len(json.dumps(resolved_arguments))
                > MAX_ARGUMENT_CHARS
            ):

                raise ValueError(
                    "Resolved arguments exceed size budget."
                )

            # Validate resolved arguments

            validated_arguments = validate_arguments(
                step.tool,
                resolved_arguments
            )

            # Invoke the MCP tool

            result = await session.call_tool(
                step.tool,
                arguments=validated_arguments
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

            # Enforce result budgets

            result_chars = len(json.dumps(data))

            if result_chars > MAX_RESULT_CHARS:

                raise ValueError(
                    "Tool result exceeds size budget."
                )

            total_result_chars += result_chars

            if total_result_chars > MAX_TOTAL_RESULT_CHARS:

                raise ValueError(
                    "Cumulative result budget exceeded."
                )

            # Store intermediate results

            variables[step.save_as] = data

            # Record execution metadata

            trace.append({
                "tool": step.tool,
                "status": "completed",
                "variable": step.save_as,
                "argument_references": [
                    value["$ref"]
                    for value in step.arguments.values()
                    if reference_path(value) is not None
                ]
            })

    # Phase 3: Return selected results

    return {
        "status": "completed",
        "output": {
            name: variables[name]
            for name in program.output
            if name in variables
        },
        "execution_trace": trace,
        "tool_calls": tool_calls,
        "permission_profile": profile,
        "total_result_chars": total_result_chars,
        "execution_time_seconds": round(
            perf_counter() - started,
            3
        )
    }

