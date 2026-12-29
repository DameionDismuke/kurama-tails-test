import asyncio
import unittest

from types import SimpleNamespace
from unittest.mock import AsyncMock

from pydantic import ValidationError

from kurama.ptc import (
    Condition,
    ToolProgram,
    evaluate_condition,
    execute_program,
    step_dependencies
)

from kurama.ptc_client import (
    parallel_demo_program
)


class TestPTCParallel(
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
                        "get_available_shinobi",
                        "find_shinobi",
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

    def result(self, data):

        return SimpleNamespace(
            is_error=False,
            structured_content=data
        )

    async def mock_tool(
        self,
        name,
        arguments
    ):

        if name == "build_squad":
            return self.result(self.squad)

        if name == "get_available_shinobi":
            return self.result({"count": 5})

        return self.result({"missions": []})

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
                    "save_as": "mission",
                    "when": {
                        "variable": "history",
                        "field": "count",
                        "operator": "gt",
                        "equals": 0
                    }
                }
            ],
            "output": ["history", "mission"]
        })

    def test_numeric_condition(self):

        condition = Condition(
            variable="history",
            field="count",
            operator="gt",
            equals=0
        )

        self.assertTrue(
            evaluate_condition(
                condition,
                {"history": {"count": 2}}
            )
        )

        self.assertFalse(
            evaluate_condition(
                condition,
                {"history": {"count": 0}}
            )
        )

    def test_invalid_boolean_comparison(self):

        with self.assertRaises(ValidationError):

            Condition(
                variable="squad",
                field="validation_passed",
                operator="gt",
                equals=True
            )

    def test_condition_type_mismatch(self):

        condition = Condition(
            variable="history",
            field="count",
            operator="gt",
            equals=0
        )

        with self.assertRaises(ValueError):

            evaluate_condition(
                condition,
                {"history": {"count": True}}
            )

    def test_dependency_detection(self):

        program = parallel_demo_program()

        self.assertEqual(
            step_dependencies(program.steps[0]),
            set()
        )

        self.assertEqual(
            step_dependencies(program.steps[2]),
            {"squad"}
        )

    async def test_execution_mode_equivalence(self):

        self.session.call_tool.side_effect = (
            self.mock_tool
        )

        sequential = await execute_program(
            parallel_demo_program(),
            self.session
        )

        parallel = await execute_program(
            parallel_demo_program(),
            self.session,
            parallel=True
        )

        self.assertEqual(
            sequential["output"],
            parallel["output"]
        )

        self.assertEqual(
            sequential["execution_waves"],
            3
        )

        self.assertEqual(
            parallel["execution_waves"],
            2
        )

    async def test_independent_calls_overlap(self):

        squad_started = asyncio.Event()
        roster_started = asyncio.Event()

        async def concurrent_tool(name, arguments):

            if name == "build_squad":

                squad_started.set()

                await roster_started.wait()

                return self.result(self.squad)

            if name == "get_available_shinobi":

                roster_started.set()

                await squad_started.wait()

                return self.result({"count": 5})

            return self.result({"missions": []})

        self.session.call_tool.side_effect = (
            concurrent_tool
        )

        result = await asyncio.wait_for(
            execute_program(
                parallel_demo_program(),
                self.session,
                parallel=True
            ),
            timeout=3
        )

        self.assertEqual(
            result["tool_calls"],
            3
        )

        self.assertTrue(squad_started.is_set())
        self.assertTrue(roster_started.is_set())

    async def test_concurrency_limit(self):

        active = 0
        maximum_active = 0

        async def slow_tool(name, arguments):

            nonlocal active, maximum_active

            active += 1

            maximum_active = max(
                maximum_active,
                active
            )

            try:
                await asyncio.sleep(0.01)

                return self.result({"count": 1})

            finally:
                active -= 1

        self.session.call_tool.side_effect = (
            slow_tool
        )

        program = ToolProgram.model_validate({
            "steps": [
                {
                    "tool": "find_shinobi",
                    "arguments": {
                        "skill": "medical"
                    },
                    "save_as": f"result_{i}"
                }
                for i in range(6)
            ],
            "output": [
                f"result_{i}"
                for i in range(6)
            ]
        })

        result = await execute_program(
            program,
            self.session,
            parallel=True
        )

        self.assertEqual(maximum_active, 3)

        self.assertEqual(
            result["execution_waves"],
            2
        )

        self.assertEqual(
            result["tool_calls"],
            6
        )

    async def test_empty_history_skips_lookup(self):

        self.session.call_tool.return_value = (
            self.result({
                "count": 0,
                "missions": []
            })
        )

        result = await execute_program(
            self.history_program(),
            self.session,
            profile="history",
            parallel=True
        )

        self.assertEqual(
            result["tool_calls"],
            1
        )

        self.assertNotIn(
            "mission",
            result["output"]
        )

    async def test_history_numeric_condition(self):

        self.session.call_tool.side_effect = [
            self.result({
                "count": 1,
                "missions": [
                    {
                        "mission_id": "MISSION-001"
                    }
                ]
            }),
            self.result({
                "found": True
            })
        ]

        result = await execute_program(
            self.history_program(),
            self.session,
            profile="history",
            parallel=True
        )

        self.assertEqual(
            result["tool_calls"],
            2
        )

        self.session.call_tool.assert_awaited_with(
            "get_mission",
            arguments={
                "mission_id": "MISSION-001"
            }
        )

    async def test_failed_wave_blocks_dependents(self):

        async def failing_tool(name, arguments):

            if name == "build_squad":

                return SimpleNamespace(
                    is_error=True,
                    structured_content=None
                )

            return self.result({"count": 5})

        self.session.call_tool.side_effect = (
            failing_tool
        )

        with self.assertRaises(RuntimeError):

            await execute_program(
                parallel_demo_program(),
                self.session,
                parallel=True
            )

        invoked = [
            call.args[0]
            for call in
            self.session.call_tool.await_args_list
        ]

        self.assertNotIn(
            "search_knowledge",
            invoked
        )


if __name__ == "__main__":
    unittest.main()
