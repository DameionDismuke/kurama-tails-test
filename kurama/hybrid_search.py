from .knowledge_base import (
    retrieve_canonical_missions
)

from .vector_search import (
    retrieve_semantic_missions
)


RRF_CONSTANT = 60


def reciprocal_rank_fusion(
    lexical_results: list[dict],
    semantic_results: list[dict],
    limit: int = 3,
    k: int = RRF_CONSTANT
) -> list[dict]:

    if limit < 1:
        raise ValueError(
            "Limit must be positive."
        )

    if k < 1:
        raise ValueError(
            "Rank constant must be positive."
        )

    fused = {}

    rankings = [
        ("lexical", lexical_results),
        ("semantic", semantic_results)
    ]

    for source, results in rankings:

        seen = set()

        for rank, document in enumerate(
            results,
            start=1
        ):

            mission_id = document["mission_id"]

            if mission_id in seen:
                continue

            seen.add(mission_id)

            if mission_id not in fused:

                fused[mission_id] = {
                    **document,
                    "lexical_rank": None,
                    "semantic_rank": None,
                    "rrf_score": 0.0
                }

            record = fused[mission_id]

            record[f"{source}_rank"] = rank

            record["rrf_score"] += (
                1 / (k + rank)
            )

            for field in [
                "skill_score",
                "keyword_score",
                "relevance_score",
                "semantic_score"
            ]:

                if field in document:

                    record[field] = document[field]

    ranked = sorted(
        fused.values(),
        key=lambda record: (
            -record["rrf_score"],
            record["mission_id"]
        )
    )

    for record in ranked:

        record["rrf_score"] = round(
            record["rrf_score"],
            8
        )

    return ranked[:limit]


def retrieve_hybrid_missions(
    objective: str,
    required_skills: list[str],
    limit: int = 2
) -> list[dict]:

    if not 1 <= limit <= 3:
        raise ValueError(
            "Limit must be between 1 and 3."
        )

    lexical_results = (
        retrieve_canonical_missions(
            objective,
            required_skills,
            limit=3
        )
    )

    semantic_results = (
        retrieve_semantic_missions(
            objective,
            required_skills,
            limit=3
        )
    )

    return reciprocal_rank_fusion(
        lexical_results,
        semantic_results,
        limit=limit
    )
