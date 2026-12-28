import unittest
import json

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, AsyncMock

from kurama.vector_search import (
    cosine_similarity,
    build_vector_index,
    retrieve_semantic_missions
)

from kurama.mission_workflow import plan_mission


class TestVectorSearch(
    unittest.IsolatedAsyncioTestCase
):

    def setUp(self):

        folder = TemporaryDirectory()

        self.addCleanup(folder.cleanup)

        self.index_path = (
            Path(folder.name) / "vectors.json"
        )

        self.vectors = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0]
        ]

    def test_cosine_similarity(self):

        self.assertAlmostEqual(
            cosine_similarity(
                [1, 0],
                [1, 0]
            ),
            1.0
        )

        self.assertAlmostEqual(
            cosine_similarity(
                [1, 0],
                [0, 1]
            ),
            0.0
        )

    def test_dimension_mismatch(self):

        with self.assertRaises(ValueError):

            cosine_similarity(
                [1, 0],
                [1, 0, 0]
            )

    @patch("kurama.vector_search.embed_texts")
    def test_index_reuse(self, mock_embed):

        mock_embed.return_value = self.vectors

        first = build_vector_index(
            self.index_path
        )

        second = build_vector_index(
            self.index_path
        )

        self.assertEqual(first, second)

        mock_embed.assert_called_once()

    @patch("kurama.vector_search.embed_texts")
    def test_stale_index_rebuild(
        self,
        mock_embed
    ):

        mock_embed.return_value = self.vectors

        index = build_vector_index(
            self.index_path
        )

        index["fingerprint"] = "stale"

        self.index_path.write_text(
            json.dumps(index)
        )

        rebuilt = build_vector_index(
            self.index_path
        )

        self.assertNotEqual(
            rebuilt["fingerprint"],
            "stale"
        )

        self.assertEqual(
            mock_embed.call_count,
            2
        )

    @patch("kurama.vector_search.embed_query")
    @patch("kurama.vector_search.embed_texts")
    def test_semantic_ranking(
        self,
        mock_documents,
        mock_query
    ):

        mock_documents.return_value = (
            self.vectors
        )

        mock_query.return_value = [
            0.0, 0.0, 1.0
        ]

        results = retrieve_semantic_missions(
            "Rescue a village leader",
            ["medical"],
            limit=1,
            index_path=self.index_path
        )

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0]["mission_id"],
            "CANON-003"
        )

        self.assertAlmostEqual(
            results[0]["semantic_score"],
            1.0
        )

    @patch(
        "kurama.mission_workflow.analyze_strategy",
        new_callable=AsyncMock
    )
    @patch(
        "kurama.mission_workflow."
        "retrieve_semantic_missions"
    )
    async def test_semantic_context_injection(
        self,
        mock_retrieval,
        mock_strategy
    ):

        mock_retrieval.return_value = [
            {
                "mission_id": "CANON-003",
                "semantic_score": 0.9
            }
        ]

        mock_strategy.return_value = (
            "Consider lessons from CANON-003."
        )

        result = await plan_mission(
            "Rescue mission",
            ["medical"],
            use_semantic=True
        )

        self.assertIn(
            "CANON-003",
            result["knowledge_references"]
        )

        self.assertIn(
            "semantic_lookup_completed",
            result["execution_trace"]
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
