import unittest
import json

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from kurama.ptc import (
    ToolProgram,
    execute_program
)

from kurama.ptc_client import (
    demo_program,
    generate_program
)


class TestPTC(unittest.IsolatedAsyncioTestCase):

    def setUp(self):

        self.session = AsyncMock()

        self.session.list_tools.return_value = (
            SimpleNamespace(
                tools=[
                    SimpleNamespace(name="build_squad"),
                    SimpleNamespace(name="search_knowledge")
                ]
            )
        )

    def tool_result(self, data):

        return SimpleNamespace(
            is_error=False,
            structured_content=data
        )

    def test_unapproved_tool(self):

        program = demo_program().model_dump()

        program["steps"][0]["tool"] = "run_shell"

        with self.assertRaises(ValidationError):

            ToolProgram.model_validate(program)

    def test_duplicate_variable(self):

        program = demo_program().model_dump()

        program["steps"][1]["save_as"] = "squad"

        with self.assertRaises(ValidationError):

            ToolProgram.model_validate(program)

    def test_forward_reference(self):

        program = demo_program().model_dump()

        program["steps"][0]["when"] = {
            "variable": "precedents",
            "field": "validation_passed",
            "equals": True
        }

        with self.assertRaises(ValidationError):

            ToolProgram.model_validate(program)

    def test_step_budget(self):

        program = demo_program().model_dump()

        program["steps"] = program["steps"] * 4

        with self.assertRaises(ValidationError):

            ToolProgram.model_validate(program)

    async def test_successful_execution(self):

        self.session.call_tool.side_effect = [
            self.tool_result({
                "validation_passed": True,
                "covered_skills": [
                    "medical",
                    "stealth",
                    "strategy"
                ]
            }),
            self.tool_result({
                "missions": [
                    {"mission_id": "CANON-003"}
                ]
            })
        ]

        result = await execute_program(
            demo_program(),
            self.session
        )

        self.assertEqual(
            result["tool_calls"],
            2
        )

        self.assertIn(
            "precedents",
            result["output"]
        )

        self.assertEqual(
            self.session.call_tool.await_count,
            2
        )

    async def test_conditional_skip(self):

        self.session.call_tool.return_value = (
            self.tool_result({
                "validation_passed": False
            })
        )

        result = await execute_program(
            demo_program(),
            self.session
        )

        self.assertEqual(
            result["tool_calls"],
            1
        )

        self.assertNotIn(
            "precedents",
            result["output"]
        )

        self.assertEqual(
            result["execution_trace"][1]["status"],
            "skipped"
        )

        self.session.call_tool.assert_awaited_once()

    async def test_tool_failure(self):

        self.session.call_tool.return_value = (
            SimpleNamespace(
                is_error=True,
                structured_content=None
            )
        )

        with self.assertRaises(RuntimeError):

            await execute_program(
                demo_program(),
                self.session
            )

    async def test_unavailable_tool(self):

        self.session.list_tools.return_value = (
            SimpleNamespace(tools=[])
        )

        with self.assertRaises(ValueError):

            await execute_program(
                demo_program(),
                self.session
            )

        self.session.call_tool.assert_not_awaited()

    @patch("kurama.ptc_client.call_model")
    def test_generated_program_validation(
        self,
        mock_model
    ):

        mock_model.return_value = json.dumps({
            "steps": [],
            "output": []
        })

        with self.assertRaises(ValidationError):

            generate_program(
                "Build a rescue squad",
                []
            )


if __name__ == "__main__":
    unittest.main()
