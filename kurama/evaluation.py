import argparse
import json
import math

from pathlib import Path
from statistics import mean
from time import perf_counter

from .data import SHINOBI

from .tools import build_squad

from .knowledge_base import (
    load_canonical_missions,
    retrieve_canonical_missions
)

from .vector_search import (
    retrieve_semantic_missions
)

from .hybrid_search import (
    retrieve_hybrid_missions
)


GOLDEN_PATH = (
    Path(__file__).parent
    / "knowledge"
    / "golden_evaluation.json"
)


RETRIEVERS = {
    "lexical": retrieve_canonical_missions,
    "semantic": retrieve_semantic_missions,
    "hybrid": retrieve_hybrid_missions
}


def load_golden_dataset(
    path: Path = GOLDEN_PATH
) -> dict:

    dataset = json.loads(
        path.read_text(encoding="utf-8")
    )

    known_ids = {
        mission.mission_id
        for mission in load_canonical_missions()
    }

    case_ids = set()

    for case in dataset["retrieval_cases"]:

        if case["id"] in case_ids:

            raise ValueError(
                "Duplicate evaluation case ID."
            )

        case_ids.add(case["id"])

        relevant = case["relevant_ids"]

        if len(relevant) != len(set(relevant)):

            raise ValueError(
                "Duplicate relevance labels."
            )

        if not set(relevant).issubset(known_ids):

            raise ValueError(
                f"Unknown mission ID in {case['id']}"
            )

    for case in dataset["squad_cases"]:

        if case["id"] in case_ids:

            raise ValueError(
                "Duplicate evaluation case ID."
            )

        case_ids.add(case["id"])

    return dataset


def score_ranking(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 3
) -> dict:

    if k < 1:
        raise ValueError("K must be positive.")

    if len(retrieved_ids) != len(set(retrieved_ids)):

        raise ValueError(
            "Duplicate retrieved document IDs."
        )

    top_k = retrieved_ids[:k]

    relevant = set(relevant_ids)

    # Evaluate unanswerable queries separately.
    if not relevant:

        return {
            "answerable": False,
            "empty_retrieval": not top_k
        }

    relevance = [
        int(doc_id in relevant)
        for doc_id in top_k
    ]

    hits = sum(relevance)

    precision = hits / k

    recall = hits / len(relevant)

    reciprocal_rank = next(
        (
            1 / rank
            for rank, value in enumerate(
                relevance,
                start=1
            )
            if value
        ),
        0.0
    )

    dcg = sum(
        value / math.log2(rank + 1)
        for rank, value in enumerate(
            relevance,
            start=1
        )
    )

    ideal_dcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(
            1,
            min(len(relevant), k) + 1
        )
    )

    ndcg = dcg / ideal_dcg

    return {
        "answerable": True,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "reciprocal_rank": reciprocal_rank,
        "ndcg_at_k": ndcg,
        "hit_at_k": float(hits > 0)
    }


def evaluate_retriever(
    retriever,
    cases: list[dict],
    k: int = 2
) -> dict:

    rows = []

    for case in cases:

        started = perf_counter()

        results = retriever(
            case["objective"],
            case["required_skills"],
            limit=k
        )

        latency = (
            perf_counter() - started
        )

        retrieved_ids = [
            record["mission_id"]
            for record in results
        ]

        metrics = score_ranking(
            retrieved_ids,
            case["relevant_ids"],
            k=k
        )

        rows.append({
            "case_id": case["id"],
            "category": case["category"],
            "expected_ids": case["relevant_ids"],
            "retrieved_ids": retrieved_ids,
            "latency_seconds": round(latency, 6),
            **metrics
        })

    answerable = [
        row for row in rows
        if row["answerable"]
    ]

    unanswerable = [
        row for row in rows
        if not row["answerable"]
    ]

    def average(key):

        if not answerable:
            return None

        return round(
            mean(
                row[key]
                for row in answerable
            ),
            6
        )

    return {
        "k": k,
        "case_count": len(rows),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "summary": {
            "precision_at_k": average(
                "precision_at_k"
            ),
            "recall_at_k": average(
                "recall_at_k"
            ),
            "mrr_at_k": average(
                "reciprocal_rank"
            ),
            "ndcg_at_k": average(
                "ndcg_at_k"
            ),
            "hit_rate_at_k": average(
                "hit_at_k"
            ),
            "unanswerable_empty_rate": (
                mean(
                    row["empty_retrieval"]
                    for row in unanswerable
                )
                if unanswerable
                else None
            ),
            "mean_latency_seconds": (
                round(
                    mean(
                        row["latency_seconds"]
                        for row in rows
                    ),
                    6
                )
                if rows
                else None
            )
        },
        "cases": rows
    }


def squad_task_passes(
    case: dict,
    result: dict
) -> bool:

    roster = {
        ninja["name"]: ninja
        for ninja in SHINOBI
        if ninja["available"]
    }

    selected = result.get("selected_squad")

    if not isinstance(selected, list):
        return False

    if any(
        not isinstance(member, dict)
        or not isinstance(member.get("name"), str)
        for member in selected
    ):
        return False

    names = [
        member["name"]
        for member in selected
    ]

    # Reject duplicate or unavailable personnel.
    if len(names) != len(set(names)):
        return False

    if any(name not in roster for name in names):
        return False

    # Read skills from the trusted roster,
    # not from the generated squad response.
    actual_skills = {
        skill
        for name in names
        for skill in roster[name]["skills"]
    }

    required = set(case["canonical_skills"])

    actual_missing = required - actual_skills

    independently_validated = (
        not actual_missing
        and len(names) == case["squad_size"]
    )

    return (
        result.get("status") == "success"
        and len(names) == case["expected_size"]
        and result.get("actual_size") == len(names)
        and independently_validated
            == case["expected_valid"]
        and result.get("validation_passed")
            is case["expected_valid"]
        and actual_missing
            == set(case["expected_missing"])
        and result.get("missing_skills")
            == sorted(actual_missing)
    )


def evaluate_squad_tasks(
    cases: list[dict],
    builder=build_squad
) -> dict:

    rows = []

    for case in cases:

        started = perf_counter()

        result = builder(
            case["required_skills"],
            squad_size=case["squad_size"]
        )

        passed = squad_task_passes(
            case,
            result
        )

        rows.append({
            "case_id": case["id"],
            "passed": passed,
            "expected_valid": case["expected_valid"],
            "reported_valid": result.get(
                "validation_passed"
            ),
            "latency_seconds": round(
                perf_counter() - started,
                6
            )
        })

    passed_count = sum(
        row["passed"]
        for row in rows
    )

    return {
        "total_tasks": len(rows),
        "passed_tasks": passed_count,
        "failed_tasks": len(rows) - passed_count,
        "task_success_rate": (
            passed_count / len(rows)
            if rows
            else None
        ),
        "cases": rows
    }


def main():

    parser = argparse.ArgumentParser(
        description="KURAMA Evaluation Harness"
    )

    parser.add_argument(
        "--mode",
        choices=[
            "lexical",
            "semantic",
            "hybrid",
            "all"
        ],
        default="lexical"
    )

    parser.add_argument(
        "--k",
        type=int,
        choices=[1, 2, 3],
        default=2
    )

    parser.add_argument(
        "--output",
        type=Path
    )

    args = parser.parse_args()

    dataset = load_golden_dataset()

    modes = (
        list(RETRIEVERS)
        if args.mode == "all"
        else [args.mode]
    )

    report = {
        "dataset_version": dataset["version"],
        "retrieval": {},
        "task_evaluation": evaluate_squad_tasks(
            dataset["squad_cases"]
        )
    }

    for mode in modes:

        report["retrieval"][mode] = (
            evaluate_retriever(
                RETRIEVERS[mode],
                dataset["retrieval_cases"],
                k=args.k
            )
        )

    formatted = json.dumps(
        report,
        indent=2
    )

    print(formatted)

    if args.output:

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        args.output.write_text(
            formatted,
            encoding="utf-8"
        )


if __name__ == "__main__":
    main()
