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
    model_validator,
    StrictBool,
    StrictInt,
)


MAX_STEPS = 6
MAX_RESULT_CHARS = 32000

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

    operator: Literal[
        "eq",
        "ne",
        "gt",
        "gte",
        "lt",
        "lte"
    ] = "eq"

    equals: StrictBool | StrictInt = True

    @model_validator(mode="after")
    def validate_operator(self):

        if self.operator not in ("eq", "ne"):

            if type(self.equals) is not int:

                raise ValueError(
                    "Numeric comparisons require "
                    "an integer comparison value."
                )

        return self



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


def evaluate_condition(
    condition: Condition,
    variables: dict
) -> bool:

    value = resolve_reference(
        [condition.variable, condition.field],
        variables
    )

    expected = condition.equals

    if type(value) is not type(expected):

        raise ValueError(
            "Condition operands must have "
            "matching types."
        )

    match condition.operator:

        case "eq":
            return value == expected

        case "ne":
            return value != expected

        case "gt":
            return value > expected

        case "gte":
            return value >= expected

        case "lt":
            return value < expected

        case "lte":
            return value <= expected

        case _:
            raise ValueError(
                "Unsupported condition operator."
            )

    

def step_dependencies(
    step: ToolStep
) -> set[str]:

    dependencies = set()

    if step.when is not None:

        dependencies.add(
            step.when.variable
        )

    for value in step.arguments.values():

        path = reference_path(value)

        if path is not None:

            dependencies.add(path[0])

    return dependencies

MAX_CONCURRENCY = 3

CONCURRENT_TOOLS = frozenset({
    "find_shinobi",
    "get_available_shinobi",
    "build_squad"
})


async def execute_program(
    program: ToolProgram,
    session,
    *,
    profile: str = "default",
    parallel: bool = False
) -> dict:

    program = ToolProgram.model_validate(
        program.model_dump()
    )

    allowed_tools = get_allowed_tools(profile)

    started = perf_counter()

    variables = {}
    trace = []
    settled = set()

    tool_calls = 0
    total_result_chars = 0
    wave_count = 0

    dependencies = {
        step.save_as: step_dependencies(step)
        for step in program.steps
    }

    pending = list(program.steps)

    async def invoke_tool(step, arguments):

        call_started = perf_counter()

        result = await session.call_tool(
            step.tool,
            arguments=arguments
        )

        if result.is_error:

            raise RuntimeError(
                f"MCP tool failed: {step.tool}"
            )

        data = result.structured_content

        if not isinstance(data, dict):

            raise ValueError(
                "Expected structured MCP result."
            )

        result_chars = len(json.dumps(data))

        if result_chars > MAX_RESULT_CHARS:

            raise ValueError(
                "Tool result exceeds size budget."
            )

        duration = round(
            perf_counter() - call_started,
            3
        )

        return data, result_chars, duration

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

        # Phase 2: Dependency-aware scheduling

        while pending:

            ready = [
                step
                for step in pending
                if dependencies[
                    step.save_as
                ].issubset(settled)
            ]

            if not ready:

                raise RuntimeError(
                    "Unresolved program dependencies."
                )

            # Sequential execution remains the default.

            batch = [ready[0]]

            if (
                parallel
                and ready[0].tool in CONCURRENT_TOOLS
            ):

                for candidate in ready[1:]:

                    if len(batch) >= MAX_CONCURRENCY:
                        break

                    if candidate.tool not in CONCURRENT_TOOLS:
                        break

                    batch.append(candidate)

            wave_count += 1
            prepared = []

            # Resolve conditions and arguments
            # before launching the current batch.

            for step in batch:

                pending.remove(step)

                skip_reason = None

                if step.when is not None:

                    if step.when.variable not in variables:

                        skip_reason = "dependency_skipped"

                    elif not evaluate_condition(
                        step.when,
                        variables
                    ):

                        skip_reason = "condition_not_met"

                if skip_reason is not None:

                    trace.append({
                        "tool": step.tool,
                        "variable": step.save_as,
                        "status": "skipped",
                        "reason": skip_reason,
                        "wave": wave_count
                    })

                    settled.add(step.save_as)

                    continue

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

                validated_arguments = validate_arguments(
                    step.tool,
                    resolved_arguments
                )

                prepared.append(
                    (step, validated_arguments)
                )

            # Phase 3: Execute the prepared batch

            if not prepared:
                continue

            if tool_calls + len(prepared) > MAX_STEPS:

                raise RuntimeError(
                    "Tool call budget exceeded."
                )

            tool_calls += len(prepared)

            results = await asyncio.gather(
                *[
                    invoke_tool(step, arguments)
                    for step, arguments in prepared
                ],
                return_exceptions=True
            )

            # Fail the wave before publishing
            # any of its results.

            for result in results:

                if isinstance(result, BaseException):

                    raise result

            wave_result_chars = sum(
                result[1]
                for result in results
            )

            if (
                total_result_chars + wave_result_chars
                > MAX_TOTAL_RESULT_CHARS
            ):

                raise ValueError(
                    "Cumulative result budget exceeded."
                )

            total_result_chars += wave_result_chars

            # Phase 4: Publish completed results

            for (step, _), result in zip(
                prepared,
                results
            ):

                data, result_chars, duration = result

                variables[step.save_as] = data

                settled.add(step.save_as)

                trace.append({
                    "tool": step.tool,
                    "variable": step.save_as,
                    "status": "completed",
                    "wave": wave_count,
                    "duration_seconds": duration,
                    "result_chars": result_chars,
                    "argument_references": [
                        value["$ref"]
                        for value in step.arguments.values()
                        if reference_path(value) is not None
                    ]
                })

    # Phase 5: Return selected results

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
        "execution_mode": (
            "parallel" if parallel else "sequential"
        ),
        "execution_waves": wave_count,
        "total_result_chars": total_result_chars,
        "execution_time_seconds": round(
            perf_counter() - started,
            3
        )
    }
