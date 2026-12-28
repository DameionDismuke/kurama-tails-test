import unittest

from unittest.mock import (
    patch,
    AsyncMock
)

from kurama.hybrid_search import (
    reciprocal_rank_fusion,
    retrieve_hybrid_missions
)

from kurama.mission_workflow import plan_mission


class TestHybridSearch(
    unittest.IsolatedAsyncioTestCase
):

    def test_rrf_score(self):

        results = reciprocal_rank_fusion(
            [{"mission_id": "CANON-001"}],
            [{"mission_id": "CANON-001"}]
        )

        self.assertAlmostEqual(
            results[0]["rrf_score"],
            2 / 61
        )

    def test_document_deduplication(self):

        lexical = [
            {"mission_id": "CANON-001"},
            {"mission_id": "CANON-003"}
        ]

        semantic = [
            {"mission_id": "CANON-003"},
            {"mission_id": "CANON-002"}
        ]

        results = reciprocal_rank_fusion(
            lexical,
            semantic
        )

        self.assertEqual(len(results), 3)

        self.assertEqual(
            results[0]["mission_id"],
            "CANON-003"
        )

    def test_empty_results(self):

        results = reciprocal_rank_fusion(
            [],
            []
        )

        self.assertEqual(results, [])

    def test_retrieval_limit(self):

        results = reciprocal_rank_fusion(
            [
                {"mission_id": "CANON-001"},
                {"mission_id": "CANON-002"}
            ],
            [{"mission_id": "CANON-003"}],
            limit=1
        )

        self.assertEqual(len(results), 1)

    @patch(
        "kurama.hybrid_search."
        "retrieve_semantic_missions"
    )
    @patch(
        "kurama.hybrid_search."
        "retrieve_canonical_missions"
    )
    def test_hybrid_retrieval(
        self,
        mock_lexical,
        mock_semantic
    ):

        mock_lexical.return_value = [
            {
                "mission_id": "CANON-003",
                "relevance_score": 0.4
            }
        ]

        mock_semantic.return_value = [
            {
                "mission_id": "CANON-003",
                "semantic_score": 0.8
            }
        ]

        results = retrieve_hybrid_missions(
            "Rescue mission",
            ["medical"]
        )

        self.assertEqual(
            results[0]["mission_id"],
            "CANON-003"
        )

        self.assertEqual(
            results[0]["lexical_rank"],
            1
        )

        self.assertEqual(
            results[0]["semantic_rank"],
            1
        )

        self.assertEqual(
            results[0]["semantic_score"],
            0.8
        )

        mock_lexical.assert_called_once_with(
            "Rescue mission",
            ["medical"],
            limit=3
        )

        mock_semantic.assert_called_once_with(
            "Rescue mission",
            ["medical"],
            limit=3
        )

    @patch(
        "kurama.mission_workflow.analyze_strategy",
        new_callable=AsyncMock
    )
    @patch(
        "kurama.mission_workflow."
        "retrieve_hybrid_missions"
    )
    async def test_hybrid_context_injection(
        self,
        mock_retrieval,
        mock_strategy
    ):

        mock_retrieval.return_value = [
            {
                "mission_id": "CANON-003",
                "rrf_score": 0.03278689
            }
        ]

        mock_strategy.return_value = (
            "Consider lessons from CANON-003."
        )

        result = await plan_mission(
            "Rescue mission",
            ["medical"],
            use_hybrid=True
        )

        self.assertIn(
            "CANON-003",
            result["knowledge_references"]
        )

        self.assertIn(
            "hybrid_lookup_completed",
            result["execution_trace"]
        )

        mock_retrieval.assert_called_once_with(
            "Rescue mission",
            ["medical"],
            limit=2
        )

        mock_strategy.assert_awaited_once()

        self.assertEqual(
            mock_strategy.await_args.kwargs[
                "canonical_context"
            ],
            mock_retrieval.return_value
        )


if __name__ == "__main__":
    unittest.main()
