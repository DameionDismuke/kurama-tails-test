import os
import json
import math

from urllib.request import Request, urlopen


EMBEDDING_MODEL = "nomic-embed-text:v1.5"

OLLAMA_URL = os.getenv(
    "OLLAMA_API_BASE",
    "http://localhost:11434"
).rstrip("/")


def embed_texts(
    texts: list[str]
) -> list[list[float]]:

    if not texts:
        return []

    payload = json.dumps({
        "model": EMBEDDING_MODEL,
        "input": texts,
        "truncate": False
    }).encode("utf-8")

    request = Request(
        f"{OLLAMA_URL}/api/embed",
        data=payload,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    with urlopen(request, timeout=120) as response:

        result = json.load(response)

    vectors = result["embeddings"]

    if len(vectors) != len(texts):
        raise ValueError(
            "Embedding count mismatch."
        )

    dimensions = {len(vector) for vector in vectors}

    if len(dimensions) != 1 or 0 in dimensions:
        raise ValueError(
            "Invalid embedding dimensions."
        )

    for vector in vectors:
        if not all(math.isfinite(x) for x in vector):
            raise ValueError(
                "Non-finite embedding values."
            )

    return vectors


def embed_query(text: str) -> list[float]:

    return embed_texts([
        f"search_query: {text}"
    ])[0]
