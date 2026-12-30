import unittest

from kurama.evaluation import (
    load_golden_dataset,
    score_ranking,
    evaluate_retriever,
    evaluate_squad_tasks,
    squad_task_passes
)

from kurama.knowledge_base import (
    retrieve_canonical_missions
)

from kurama.tools import build_squad


class TestEvaluation(unittest.TestCase):

    def test_perfect_ranking(self):

        result = score_ranking(
            ["CANON-003"],
            ["CANON-003"],
            k=1
        )

        self.assertEqual(
            result["precision_at_k"], 1.0
        )

        self.assertEqual(
            result["recall_at_k"], 1.0
        )

        self.assertEqual(
            result["reciprocal_rank"], 1.0
        )

        self.assertAlmostEqual(
            result["ndcg_at_k"], 1.0
        )

    def test_late_relevant_document(self):

        result = score_ranking(
            ["CANON-001", "CANON-003"],
            ["CANON-003"],
            k=2
        )

        self.assertEqual(
            result["precision_at_k"], 0.5
        )

        self.assertEqual(
            result["recall_at_k"], 1.0
        )

        self.assertEqual(
            result["reciprocal_rank"], 0.5
        )

        self.assertAlmostEqual(
            result["ndcg_at_k"],
            0.6309297536
        )

    def test_missing_relevant_document(self):

        result = score_ranking(
            ["CANON-001"],
            ["CANON-003"],
            k=1
        )

        self.assertEqual(
            result["recall_at_k"], 0.0
        )

        self.assertEqual(
            result["hit_at_k"], 0.0
        )

        self.assertEqual(
            result["reciprocal_rank"], 0.0
        )

    def test_multiple_relevant_documents(self):

        result = score_ranking(
            ["CANON-001", "CANON-002"],
            [
                "CANON-001",
                "CANON-002",
                "CANON-003"
            ],
            k=2
        )

        self.assertEqual(
            result["precision_at_k"], 1.0
        )

        self.assertAlmostEqual(
            result["recall_at_k"], 2 / 3
        )

        self.assertAlmostEqual(
            result["ndcg_at_k"], 1.0
        )

    def test_duplicate_documents_rejected(self):

        with self.assertRaises(ValueError):

            score_ranking(
                ["CANON-001", "CANON-001"],
                ["CANON-001"],
                k=2
            )

    def test_invalid_cutoff(self):

        with self.assertRaises(ValueError):

            score_ranking([], [], k=0)

    def test_unanswerable_query(self):

        empty = score_ranking([], [], k=2)

        nonempty = score_ranking(
            ["CANON-001"],
            [],
            k=2
        )

        self.assertFalse(empty["answerable"])

        self.assertTrue(
            empty["empty_retrieval"]
        )

        self.assertFalse(
            nonempty["empty_retrieval"]
        )

    def test_golden_dataset_loading(self):

        dataset = load_golden_dataset()

        self.assertEqual(
            dataset["version"], "1.0.0"
        )

        self.assertEqual(
            len(dataset["retrieval_cases"]), 9
        )

        self.assertEqual(
            len(dataset["squad_cases"]), 4
        )

    def test_lexical_retrieval_baseline(self):

        dataset = load_golden_dataset()

        cases = [
            case
            for case in dataset["retrieval_cases"]
            if case["id"] == "RET-003"
        ]

        result = evaluate_retriever(
            retrieve_canonical_missions,
            cases,
            k=1
        )

        self.assertEqual(
            result["summary"]["recall_at_k"],
            1.0
        )

    def test_metric_aggregation(self):

        cases = [
            {
                "id": "A",
                "category": "keyword",
                "objective": "Rescue",
                "required_skills": ["medical"],
                "relevant_ids": ["CANON-003"]
            },
            {
                "id": "B",
                "category": "semantic",
                "objective": "Escort",
                "required_skills": ["combat"],
                "relevant_ids": ["CANON-001"]
            },
            {
                "id": "C",
                "category": "unanswerable",
                "objective": "Unknown topic",
                "required_skills": ["unknown"],
                "relevant_ids": []
            }
        ]

        def mock_retriever(
            objective,
            required_skills,
            limit
        ):

            return [
                {"mission_id": "CANON-003"}
            ]

        result = evaluate_retriever(
            mock_retriever,
            cases,
            k=1
        )

        self.assertEqual(
            result["summary"]["recall_at_k"],
            0.5
        )

        self.assertEqual(
            result["summary"]["mrr_at_k"],
            0.5
        )

        self.assertEqual(
            result["answerable_count"], 2
        )

        self.assertEqual(
            result["summary"][
                "unanswerable_empty_rate"
            ],
            0.0
        )

    def test_squad_task_success(self):

        dataset = load_golden_dataset()

        report = evaluate_squad_tasks(
            dataset["squad_cases"]
        )

        self.assertEqual(
            report["passed_tasks"], 4
        )

        self.assertEqual(
            report["task_success_rate"],
            1.0
        )

    def test_unavailable_personnel_rejected(self):

        dataset = load_golden_dataset()

        case = dataset["squad_cases"][0]

        result = build_squad(
            case["required_skills"],
            squad_size=case["squad_size"]
        )

        # Simulate an incorrect tool response.
        result["selected_squad"][0] = {
            "name": "Kakashi"
        }

        result["validation_passed"] = True

        self.assertFalse(
            squad_task_passes(case, result)
        )


if __name__ == "__main__":
    unittest.main()
