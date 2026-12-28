import json
import math
import hashlib

from pathlib import Path

from .embeddings import (
    EMBEDDING_MODEL,
    embed_texts,
    embed_query
)

from .knowledge_base import (
    CanonicalMission,
    load_canonical_missions
)


INDEX_PATH = Path(".adk/canonical_vectors.json")


def cosine_similarity(
    a: list[float],
    b: list[float]
) -> float:

    if len(a) != len(b):
        raise ValueError(
            "Vector dimensions do not match."
        )

    dot_product = sum(
        x * y for x, y in zip(a, b)
    )

    norm_a = math.sqrt(
        sum(x * x for x in a)
    )

    norm_b = math.sqrt(
        sum(y * y for y in b)
    )

    if not norm_a or not norm_b:
        raise ValueError(
            "Cannot compare zero vectors."
        )

    return dot_product / (norm_a * norm_b)


def document_text(
    mission: CanonicalMission
) -> str:

    return "\n".join([
        mission.title,
        mission.objective,
        mission.outcome,
        "Skills: " + ", ".join(
            mission.retrieval_tags
        ),
        "Keywords: " + ", ".join(
            mission.keywords
        ),
        "Inferred lessons: " + " ".join(
            mission.lessons_inferred
        )
    ])


def build_vector_index(
    index_path: Path = INDEX_PATH,
    force: bool = False
) -> dict:

    missions = load_canonical_missions()

    documents = [
        {
            "mission_id": mission.mission_id,
            "text": (
                "search_document: "
                + document_text(mission)
            )
        }
        for mission in missions
    ]

    fingerprint = hashlib.sha256(
        json.dumps({
            "model": EMBEDDING_MODEL,
            "documents": documents
        }, sort_keys=True).encode("utf-8")
    ).hexdigest()

    if index_path.exists() and not force:

        try:
            index = json.loads(
                index_path.read_text(
                    encoding="utf-8"
                )
            )

            if (
                index["fingerprint"]
                == fingerprint
            ):
                return index

        except (ValueError, KeyError, TypeError):
            pass

    vectors = embed_texts([
        document["text"]
        for document in documents
    ])

    index = {
        "model": EMBEDDING_MODEL,
        "fingerprint": fingerprint,
        "dimensions": (
            len(vectors[0]) if vectors else 0
        ),
        "vectors": {
            document["mission_id"]: vector
            for document, vector in zip(
                documents, vectors
            )
        }
    }

    index_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    index_path.write_text(
        json.dumps(index),
        encoding="utf-8"
    )

    return index


def retrieve_semantic_missions(
    objective: str,
    required_skills: list[str],
    limit: int = 3,
    *,
    index_path: Path = INDEX_PATH
) -> list[dict]:

    if not 1 <= limit <= 3:
        raise ValueError(
            "Limit must be between 1 and 3."
        )

    index = build_vector_index(index_path)

    query_text = (
        objective
        + "\nRequired skills: "
        + ", ".join(required_skills)
    )

    query_vector = embed_query(query_text)

    ranked = []

    for mission in load_canonical_missions():

        vector = index["vectors"][
            mission.mission_id
        ]

        score = cosine_similarity(
            query_vector,
            vector
        )

        record = mission.model_dump(
            mode="json"
        )

        record["semantic_score"] = round(
            score, 4
        )

        ranked.append((score, record))

    ranked.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return [
        record
        for _, record in ranked[:limit]
    ]
