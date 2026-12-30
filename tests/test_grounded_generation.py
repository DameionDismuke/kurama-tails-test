import json
import unittest

from unittest.mock import Mock

from kurama.knowledge_base import (
    load_canonical_missions
)

from kurama.grounded_generation import (
    filter_evidence,
    run_grounded
)


class TestGroundedGeneration(
    unittest.TestCase
):

    def setUp(self):

        self.archive = {
            mission.mission_id:
                mission.model_dump(mode="json")
            for mission in
            load_canonical_missions()
        }

        self.source = self.archive[
            "CANON-002"
        ]

        self.record = {
            **self.source,
            "relevance_score": 0.8,
            "semantic_score": 0.85
        }

        self.retriever = Mock(
            return_value=[self.record]
        )

        self.model = Mock(
            return_value=self.valid_draft()
        )

    def valid_draft(self):

        return json.dumps({
            "status": "answered",
            "claims": [
                {
                    "mission_id": "CANON-002",
                    "field": "outcome",
                    "quote": self.source[
                        "outcome"
                    ]
                }
            ]
        })

    def run_query(self, **kwargs):

        return run_grounded(
            "Was Sasuke retrieved?",
            ["strategy"],
            retriever=self.retriever,
            model=self.model,
            **kwargs
        )

    def test_weak_evidence_filtered(self):

        records = [{
            "mission_id": "CANON-001",
            "relevance_score": 0.1
        }]

        result = filter_evidence(
            records,
            "lexical"
        )

        self.assertEqual(result, [])

    def test_hybrid_semantic_acceptance(self):

        records = [{
            "mission_id": "CANON-003",
            "relevance_score": 0.1,
            "semantic_score": 0.8
        }]

        result = filter_evidence(
            records,
            "hybrid"
        )

        self.assertEqual(
            len(result),
            1
        )

    def test_rrf_only_is_insufficient(self):

        records = [{
            "mission_id": "CANON-003",
            "rrf_score": 0.032
        }]

        result = filter_evidence(
            records,
            "hybrid"
        )

        self.assertEqual(result, [])

    def test_no_evidence_skips_model(self):

        self.retriever.return_value = []

        result = self.run_query()

        self.assertEqual(
            result["status"],
            "abstained"
        )

        self.model.assert_not_called()

    def test_valid_grounded_answer(self):

        # Simulate altered retrieval text.
        self.record["outcome"] = (
            "Untrusted replacement text."
        )

        result = self.run_query()

        self.assertEqual(
            result["status"],
            "answered"
        )

        self.assertEqual(
            result["citations"],
            ["CANON-002"]
        )

        self.assertIn(
            self.source["outcome"],
            result["answer"]
        )

        self.assertNotIn(
            "Untrusted replacement text.",
            result["answer"]
        )

    def test_fabricated_citation_rejected(self):

        draft = json.loads(
            self.valid_draft()
        )

        draft["claims"][0][
            "mission_id"
        ] = "CANON-999"

        self.model.return_value = (
            json.dumps(draft)
        )

        result = self.run_query()

        self.assertEqual(
            result["status"],
            "rejected"
        )

        self.assertIsNone(
            result["answer"]
        )

    def test_unretrieved_citation_rejected(self):

        draft = json.loads(
            self.valid_draft()
        )

        draft["claims"][0] = {
            "mission_id": "CANON-003",
            "field": "outcome",
            "quote": self.archive[
                "CANON-003"
            ]["outcome"]
        }

        self.model.return_value = (
            json.dumps(draft)
        )

        result = self.run_query()

        self.assertEqual(
            result["status"],
            "rejected"
        )

    def test_altered_evidence_rejected(self):

        draft = json.loads(
            self.valid_draft()
        )

        draft["claims"][0]["quote"] = (
            "The squad successfully "
            "retrieved Sasuke."
        )

        self.model.return_value = (
            json.dumps(draft)
        )

        result = self.run_query()

        self.assertEqual(
            result["status"],
            "rejected"
        )

        self.assertIsNone(
            result["answer"]
        )

    def test_model_abstention(self):

        self.model.return_value = json.dumps({
            "status": "abstained",
            "claims": []
        })

        result = self.run_query()

        self.assertEqual(
            result["status"],
            "abstained"
        )

        self.assertEqual(
            result["claims"],
            []
        )

    def test_judge_rejects_insufficient_answer(self):

        self.model.side_effect = [
            self.valid_draft(),
            json.dumps({
                "relevant": True,
                "sufficient": False
            })
        ]

        result = self.run_query(
            use_judge=True
        )

        self.assertEqual(
            result["status"],
            "abstained"
        )

        self.assertEqual(
            self.model.call_count,
            2
        )

        self.assertIsNone(
            result["answer"]
        )

    def test_judge_accepts_grounded_answer(self):

        self.model.side_effect = [
            self.valid_draft(),
            json.dumps({
                "relevant": True,
                "sufficient": True
            })
        ]

        result = self.run_query(
            use_judge=True
        )

        self.assertEqual(
            result["status"],
            "answered"
        )

        self.assertTrue(
            result["judge"]["sufficient"]
        )

    def test_invalid_model_schema(self):

        self.model.return_value = (
            '{"answer": "invented response"}'
        )

        result = self.run_query()

        self.assertEqual(
            result["status"],
            "rejected"
        )

        self.assertEqual(
            result["reason"],
            "invalid_model_schema"
        )


if __name__ == "__main__":
    unittest.main()
