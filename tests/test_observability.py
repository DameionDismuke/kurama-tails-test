import io
import json
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from kurama.observability import (
    Trace,
    record_model_usage
)

from kurama.grounded_generation import (
    run_grounded
)

from kurama.knowledge_base import (
    load_canonical_missions
)

from kurama.ptc_client import call_model


class TestObservability(unittest.TestCase):

    def setUp(self):

        self.trace = Trace()

        archive = {
            mission.mission_id:
                mission.model_dump(mode="json")
            for mission in load_canonical_missions()
        }

        self.source = archive["CANON-002"]

        self.retriever = Mock(return_value=[
            {
                **self.source,
                "relevance_score": 0.8
            }
        ])

        self.draft = json.dumps({
            "status": "answered",
            "claims": [{
                "mission_id": "CANON-002",
                "field": "outcome",
                "quote": self.source["outcome"]
            }]
        })

        self.model = Mock(
            return_value=self.draft
        )

    def run_query(self, **kwargs):

        return run_grounded(
            "Was Sasuke retrieved?",
            ["strategy"],
            trace=self.trace,
            model=self.model,
            retriever=self.retriever,
            **kwargs
        )

    def test_parent_child_relationship(self):

        with self.trace.span("root"):

            with self.trace.span("child"):
                pass

        root, child = self.trace.spans

        self.assertEqual(
            root["span_id"],
            child["parent_span_id"]
        )

        self.assertEqual(
            root["trace_id"],
            child["trace_id"]
        )

        self.assertIsNone(
            root["parent_span_id"]
        )

        self.assertGreaterEqual(
            child["duration_ms"], 0
        )

    def test_error_recorded(self):

        with self.assertRaises(RuntimeError):

            with self.trace.span("root"):

                raise RuntimeError(
                    "Simulated failure"
                )

        span = self.trace.spans[0]

        self.assertEqual(
            span["status"], "error"
        )

        self.assertEqual(
            span["attributes"]["error_type"],
            "RuntimeError"
        )

        self.assertIsNotNone(
            span["duration_ms"]
        )

    def test_context_restored(self):

        with self.trace.span("root"):

            with self.trace.span("child"):
                pass

            with self.trace.span("sibling"):
                pass

        root, child, sibling = (
            self.trace.spans
        )

        self.assertEqual(
            child["parent_span_id"],
            sibling["parent_span_id"]
        )

        self.assertEqual(
            sibling["parent_span_id"],
            root["span_id"]
        )

    def test_token_usage(self):

        with self.trace.span("root"):

            with self.trace.span(
                "llm_generation"
            ):

                record_model_usage({
                    "prompt_eval_count": 100,
                    "eval_count": 25,
                    "total_duration": 500000000
                }, "test-model")

        summary = self.trace.report()[
            "summary"
        ]

        self.assertEqual(
            summary["total_tokens"], 125
        )

        usage = self.trace.spans[1][
            "model_usage"
        ][0]

        self.assertEqual(
            usage["provider_duration_ms"],
            500.0
        )

    def test_missing_usage_is_unknown(self):

        with self.trace.span("root"):

            with self.trace.span(
                "llm_generation"
            ):
                pass

        self.assertIsNone(
            self.trace.report()["summary"][
                "total_tokens"
            ]
        )

    def test_trace_persistence(self):

        with self.trace.span("root"):
            pass

        with TemporaryDirectory() as tmp:

            path = self.trace.save(
                Path(tmp)
            )

            self.assertTrue(path.exists())

            report = json.loads(
                path.read_text()
            )

            self.assertEqual(
                report["trace_id"],
                self.trace.trace_id
            )

    @patch("kurama.ptc_client.urlopen")
    def test_model_client_instrumentation(
        self,
        mock_urlopen
    ):

        mock_urlopen.return_value.__enter__.return_value = (
            io.StringIO(json.dumps({
                "message": {
                    "content": "example response"
                },
                "prompt_eval_count": 80,
                "eval_count": 20
            }))
        )

        with self.trace.span("root"):

            with self.trace.span(
                "llm_generation"
            ):

                response = call_model(
                    "system",
                    "user"
                )

        self.assertEqual(
            response,
            "example response"
        )

        self.assertEqual(
            self.trace.report()["summary"][
                "total_tokens"
            ],
            100
        )

    def test_successful_grounded_trace(self):

        result = self.run_query()

        self.assertEqual(
            result["status"], "answered"
        )

        names = [
            span["name"]
            for span in self.trace.spans
        ]

        self.assertEqual(names, [
            "grounded_request",
            "retrieval",
            "evidence_filtering",
            "llm_generation",
            "citation_validation",
            "response_rendering"
        ])

        self.assertEqual(
            self.trace.report()["summary"][
                "outcome"
            ],
            "answered"
        )

        # Raw model output should not be logged.
        self.assertNotIn(
            self.source["outcome"],
            json.dumps(self.trace.report())
        )

    def test_abstention_skips_model(self):

        self.retriever.return_value = []

        result = self.run_query()

        self.assertEqual(
            result["status"],
            "abstained"
        )

        summary = self.trace.report()[
            "summary"
        ]

        self.assertEqual(
            summary["model_stage_count"], 0
        )

        self.assertEqual(
            summary["total_tokens"], 0
        )

        self.model.assert_not_called()

    def test_judge_rejection_trace(self):

        self.model.side_effect = [
            self.draft,
            json.dumps({
                "relevant": True,
                "sufficient": False
            })
        ]

        result = self.run_query(
            use_judge=True
        )

        self.assertEqual(
            result["status"], "abstained"
        )

        judge = next(
            span
            for span in self.trace.spans
            if span["name"] == "llm_judge"
        )

        self.assertFalse(
            judge["attributes"]["sufficient"]
        )

        self.assertEqual(
            judge["status"], "ok"
        )

        self.assertEqual(
            self.trace.report()["summary"][
                "model_stage_count"
            ],
            2
        )


if __name__ == "__main__":
    unittest.main()
