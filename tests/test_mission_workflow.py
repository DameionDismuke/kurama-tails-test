import unittest

from unittest.mock import AsyncMock, patch

from kurama.mission_workflow import plan_mission


class TestMissionWorkflow(
    unittest.IsolatedAsyncioTestCase
):

    @patch(
        "kurama.mission_workflow.analyze_strategy",
        new_callable=AsyncMock
    )
    async def test_successful_mission(self, mock_strategy):

        mock_strategy.return_value = (
            "Use a coordinated rescue strategy."
        )

        result = await plan_mission(
            "Rescue mission",
            ["medical", "stealth", "strategy"],
            3
        )

        self.assertEqual(
            result["status"],
            "planning_completed"
        )

        self.assertTrue(
            result["squad"]["validation_passed"]
        )

        mock_strategy.assert_awaited_once_with(
            "Rescue mission",
            result["squad"]
        )

        self.assertEqual(
            result["execution_trace"],
            [
                "mission_received",
                "squad_selection_completed",
                "validation_passed",
                "strategy_started",
                "strategy_completed"
            ]
        )

    @patch(
        "kurama.mission_workflow.analyze_strategy",
        new_callable=AsyncMock
    )
    async def test_invalid_mission(self, mock_strategy):

        result = await plan_mission(
            "Rescue mission",
            ["medical", "teleportation"],
            3
        )

        self.assertEqual(
            result["status"],
            "needs_review"
        )

        self.assertIsNone(result["strategy"])

        mock_strategy.assert_not_awaited()

    @patch(
        "kurama.mission_workflow.analyze_strategy",
        new_callable=AsyncMock
    )
    async def test_empty_strategy(self, mock_strategy):

        mock_strategy.return_value = ""

        result = await plan_mission(
            "Rescue mission",
            ["medical"],
            3
        )

        self.assertEqual(
            result["status"],
            "analysis_unavailable"
        )


if __name__ == "__main__":
    unittest.main()
