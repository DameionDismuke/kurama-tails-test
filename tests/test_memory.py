import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from kurama.memory import (
    calculate_relevance,
    retrieve_relevant_missions
)

from kurama.mission_store import MissionStore
from kurama.mission_state import MissionState
from kurama.mission_workflow import plan_mission
from kurama.tools import build_squad


class TestMemory(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        folder = TemporaryDirectory()

        self.addCleanup(folder.cleanup)

        self.store = MissionStore(
            str(Path(folder.name) / "test.db")
        )

    def save_mission(self, objective, skills):

        mission = MissionState(
            objective=objective,
            squad=build_squad(skills, 3)
        )

        self.store.save(mission)

        return mission

    def test_relevance_score(self):

        score = calculate_relevance(
            {"medical", "stealth"},
            {"medical", "strategy"}
        )

        self.assertAlmostEqual(score, 1 / 3)

    def test_relevant_memory_ranking(self):

        exact = self.save_mission(
            "Rescue mission",
            ["medical", "stealth"]
        )

        self.save_mission(
            "Medical evacuation",
            ["medical", "teleportation"]
        )

        self.save_mission(
            "Clone training",
            ["clones"]
        )

        memories = retrieve_relevant_missions(
            ["medical", "stealth"],
            self.store
        )

        self.assertEqual(len(memories), 2)

        self.assertEqual(
            memories[0]["mission_id"],
            exact.mission_id
        )

        self.assertEqual(
            memories[0]["relevance_score"],
            1.0
        )

    def test_memory_limit(self):

        for index in range(5):

            self.save_mission(
                f"Mission {index}",
                ["medical"]
            )

        memories = retrieve_relevant_missions(
            ["medical"],
            self.store
        )

        self.assertEqual(len(memories), 3)

    @patch(
        "kurama.mission_workflow.analyze_strategy",
        new_callable=AsyncMock
    )
    async def test_context_injection(
        self,
        mock_strategy
    ):

        previous = self.save_mission(
            "Previous rescue",
            ["medical"]
        )

        mock_strategy.return_value = (
            "Use verified medical capabilities."
        )

        result = await plan_mission(
            "New rescue",
            ["medical"],
            memory_store=self.store
        )

        self.assertIn(
            previous.mission_id,
            result["memory_references"]
        )

        mock_strategy.assert_awaited_once()

        context = (
            mock_strategy.await_args.kwargs[
                "memory_context"
            ]
        )

        self.assertEqual(
            context[0]["mission_id"],
            previous.mission_id
        )

    def test_empty_memory(self):

        memories = retrieve_relevant_missions(
            ["medical"],
            self.store
        )

        self.assertEqual(memories, [])


if __name__ == "__main__":
    unittest.main()
