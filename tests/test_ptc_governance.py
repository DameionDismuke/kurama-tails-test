import unittest

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from kurama.ptc import (
    ToolProgram,
    execute_program,
    resolve_reference
)

from kurama.ptc_client import demo_program


class TestPTCGovernance(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        self.session = AsyncMock()

        self.session.list_tools.return_value = (
            SimpleNamespace(
                tools=[
                    SimpleNamespace(name=name)
                    for name in [
                        "build_squad",
                        "search_knowledge",
                        "search_mission_history",
                        "get_mission"
                    ]
                ]
            )
        )

        self.squad = {
            "validation_passed": True,
            "covered_skills": [
                "medical",
                "stealth",
                "strategy"
            ]
        }

    def tool_result(self, data):

        return SimpleNamespace(
            is_error=False,
            structured_content=data
        )

    def history_program(self):

        return ToolProgram.model_validate({
            "steps": [
                {
                    "tool": "search_mission_history",
                    "arguments": {
                        "required_skills": ["medical"]
                    },
                    "save_as": "history"
                },
                {
                    "tool": "get_mission",
                    "arguments": {
                        "mission_id": {
                            "$ref":
                                "history.missions.0.mission_id"
                        }
                    },
                    "save_as": "mission"
                }
            ],
            "output": ["mission"]
        })

    def test_forward_argument_reference(self):

        program = demo_program().model_dump()

        program["steps"][0]["arguments"][
            "required_skills"
        ] = {
            "$ref": "precedents.skills"
        }

        with self.assertRaises(ValidationError):

            ToolProgram.model_validate(program)

    def test_malformed_reference(self):

        program = demo_program().model_dump()

        program["steps"][1]["arguments"][
            "required_skills"
        ] = {
            "$ref": "squad.skills()"
        }

        with self.assertRaises(ValidationError):

            ToolProgram.model_validate(program)

    def test_nested_reference(self):

        variables = {
            "squad": {
                "selected_squad": [
                    {"name": "Sakura"}
                ]
            }
        }

        value = resolve_reference(
            ["squad", "selected_squad", "0", "name"],
            variables
        )

        self.assertEqual(value, "Sakura")

    def test_missing_reference(self):

        with self.assertRaises(ValueError):

            resolve_reference(
                ["squad", "unknown_field"],
                {"squad": self.squad}
            )

    def test_reference_index_bounds(self):

        with self.assertRaises(ValueError):

            resolve_reference(
                ["squad", "covered_skills", "99"],
                {"squad": self.squad}
            )

    async def test_runtime_substitution(self):

        self.session.call_tool.side_effect = [
            self.tool_result(self.squad),
            self.tool_result({"missions": []})
        ]

        result = await execute_program(
            demo_program(),
            self.session
        )

        second_call = (
            self.session.call_tool.await_args_list[1]
        )

        self.assertEqual(
            second_call.kwargs["arguments"][
                "required_skills"
            ],
            self.squad["covered_skills"]
        )

        self.assertEqual(
            result["execution_trace"][1][
                "argument_references"
            ],
            ["squad.covered_skills"]
        )

    async def test_roster_permission_denial(self):

        with self.assertRaises(PermissionError):

            await execute_program(
                demo_program(),
                self.session,
                profile="roster"
            )

        self.session.call_tool.assert_not_awaited()

    async def test_default_history_denial(self):

        with self.assertRaises(PermissionError):

            await execute_program(
                self.history_program(),
                self.session
            )

        self.session.call_tool.assert_not_awaited()

    async def test_history_profile_execution(self):

        self.session.call_tool.side_effect = [
            self.tool_result({
                "missions": [
                    {"mission_id": "MISSION-001"}
                ]
            }),
            self.tool_result({
                "found": True,
                "mission": {
                    "mission_id": "MISSION-001"
                }
            })
        ]

        result = await execute_program(
            self.history_program(),
            self.session,
            profile="history"
        )

        self.session.call_tool.assert_awaited_with(
            "get_mission",
            arguments={
                "mission_id": "MISSION-001"
            }
        )

        self.assertTrue(
            result["output"]["mission"]["found"]
        )

    async def test_strict_argument_validation(self):

        program = demo_program().model_dump()

        program["steps"][0]["arguments"][
            "squad_size"
        ] = "3"

        with self.assertRaises(ValidationError):

            await execute_program(
                ToolProgram.model_validate(program),
                self.session
            )

        self.session.call_tool.assert_not_awaited()

    async def test_unknown_argument_rejected(self):

        program = demo_program().model_dump()

        program["steps"][0]["arguments"][
            "unexpected"
        ] = True

        with self.assertRaises(ValidationError):

            await execute_program(
                ToolProgram.model_validate(program),
                self.session
            )

        self.session.call_tool.assert_not_awaited()

    @patch(
        "kurama.ptc.MAX_TOTAL_RESULT_CHARS",
        150
    )
    async def test_cumulative_result_budget(self):

        self.session.call_tool.side_effect = [
            self.tool_result(self.squad),
            self.tool_result({
                "missions": ["x" * 100]
            })
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Cumulative"
        ):

            await execute_program(
                demo_program(),
                self.session
            )


if __name__ == "__main__":
    unittest.main()
