import unittest

from unittest.mock import AsyncMock, patch

from pydantic import ValidationError

from kurama.knowledge_base import (
    CanonicalMission,
    load_canonical_missions,
    retrieve_canonical_missions
)

from kurama.mission_workflow import plan_mission


class TestKnowledgeBase(
    unittest.IsolatedAsyncioTestCase
):

    def test_archive_loading(self):

        missions = load_canonical_missions()

        self.assertEqual(len(missions), 3)

        for mission in missions:

            self.assertEqual(
                mission.source_type,
                "canonical"
            )

            self.assertTrue(
                mission.source_urls
            )

    def test_invalid_source_type(self):

        mission = (
            load_canonical_missions()[0]
            .model_dump()
        )

        mission["source_type"] = "generated"

        with self.assertRaises(ValidationError):

            CanonicalMission.model_validate(
                mission
            )

    def test_rescue_relevance(self):

        results = retrieve_canonical_missions(
            "Rescue kidnapped Kazekage Gaara",
            ["medical", "stealth", "strategy"]
        )

        self.assertEqual(
            results[0]["mission_id"],
            "CANON-003"
        )

    def test_unrelated_query(self):

        results = retrieve_canonical_missions(
            "Bake a birthday cake",
            ["baking"]
        )

        self.assertEqual(results, [])

    @patch(
        "kurama.mission_workflow.analyze_strategy",
        new_callable=AsyncMock
    )
    async def test_knowledge_injection(
        self,
        mock_strategy
    ):

        mock_strategy.return_value = (
            "Consider lessons from CANON-003."
        )

        result = await plan_mission(
            "Rescue kidnapped Kazekage Gaara",
            ["medical", "stealth", "strategy"],
            use_knowledge=True
        )

        self.assertIn(
            "CANON-003",
            result["knowledge_references"]
        )

        mock_strategy.assert_awaited_once()

        context = (
            mock_strategy.await_args.kwargs[
                "canonical_context"
            ]
        )

        self.assertEqual(
            context[0]["mission_id"],
            "CANON-003"
        )

        self.assertIn(
            "source_urls",
            context[0]
        )


if __name__ == "__main__":
    unittest.main()
