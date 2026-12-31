import json

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4


ACTIVE_SPAN = ContextVar(
    "active_span",
    default=None
)


class Trace:

    def __init__(self):

        self.trace_id = uuid4().hex

        self.started_at = datetime.now(
            timezone.utc
        ).isoformat()

        self.spans = []

        self.started = perf_counter()

    @contextmanager
    def span(self, name: str, **attributes):

        parent = ACTIVE_SPAN.get()

        started = perf_counter()

        span = {
            "trace_id": self.trace_id,
            "span_id": uuid4().hex[:16],
            "parent_span_id": (
                parent[1]["span_id"]
                if parent and parent[0] is self
                else None
            ),
            "name": name,
            "start_offset_ms": round(
                (started - self.started) * 1000,
                3
            ),
            "duration_ms": None,
            "status": "running",
            "attributes": attributes,
            "model_usage": []
        }

        self.spans.append(span)

        token = ACTIVE_SPAN.set(
            (self, span)
        )

        try:

            yield span["attributes"]

            span["status"] = "ok"

        except BaseException as exc:

            span["status"] = "error"

            span["attributes"]["error_type"] = (
                type(exc).__name__
            )

            raise

        finally:

            span["duration_ms"] = round(
                (perf_counter() - started) * 1000,
                3
            )

            ACTIVE_SPAN.reset(token)


    def report(self) -> dict:

        roots = [
            span for span in self.spans
            if span["parent_span_id"] is None
        ]

        model_spans = [
            span for span in self.spans
            if span["name"] in {
                "llm_generation",
                "llm_judge"
            }
        ]

        usage = [
            entry
            for span in model_spans
            for entry in span["model_usage"]
        ]

        def total_tokens(key):

            if not model_spans:
                return 0

            if len(usage) != len(model_spans):
                return None

            if any(
                entry.get(key) is None
                for entry in usage
            ):
                return None

            return sum(
                entry[key]
                for entry in usage
            )

        input_tokens = total_tokens(
            "input_tokens"
        )

        output_tokens = total_tokens(
            "output_tokens"
        )

        total = (
            input_tokens + output_tokens
            if input_tokens is not None
            and output_tokens is not None
            else None
        )

        root = roots[0] if roots else {}

        return {
            "trace_id": self.trace_id,
            "started_at": self.started_at,
            "summary": {
                "duration_ms": root.get(
                    "duration_ms"
                ),
                "execution_status": root.get(
                    "status"
                ),
                "outcome": root.get(
                    "attributes", {}
                ).get("outcome"),
                "span_count": len(self.spans),
                "error_count": sum(
                    span["status"] == "error"
                    for span in self.spans
                ),
                "model_stage_count": len(
                    model_spans
                ),
                "model_usage_records": len(usage),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total
            },
            "spans": self.spans
        }

    def save(
        self,
        directory: Path = Path(".adk/traces")
    ) -> Path:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        path = directory / (
            self.trace_id + ".json"
        )

        path.write_text(
            json.dumps(
                self.report(),
                indent=2
            ),
            encoding="utf-8"
        )

        return path


def record_model_usage(
    response: dict,
    model_name: str
) -> None:

    active = ACTIVE_SPAN.get()

    if active is None:
        return

    _, span = active

    def valid_count(key):

        value = response.get(key)

        if type(value) is int and value >= 0:
            return value

        return None

    def duration_ms(key):

        value = valid_count(key)

        if value is None:
            return None

        return round(
            value / 1_000_000,
            3
        )

    span["model_usage"].append({
        "provider": "ollama",
        "model": model_name,
        "input_tokens": valid_count(
            "prompt_eval_count"
        ),
        "output_tokens": valid_count(
            "eval_count"
        ),
        "provider_duration_ms": duration_ms(
            "total_duration"
        ),
        "load_duration_ms": duration_ms(
            "load_duration"
        )
    })
