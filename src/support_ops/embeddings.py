"""Turn text into vectors for the pgvector policy search in pg_store.py.

Both embedders return DIMENSIONS numbers per text, so either fits the same vector column.

- "hash" (the default) is offline and free. Each word is hashed to one of the slots and counted,
  so texts that share words point the same way. It matches words, not meaning: a stand-in for
  tests, CI and demos without an API key.
- Any other value is an OpenAI embedding model, such as text-embedding-3-small. Those vectors
  carry meaning, so "money back" lands near "refund". The model is asked for DIMENSIONS
  numbers instead of its usual 1,536.
"""

import hashlib
import math
import re
from functools import lru_cache

from openai import OpenAI

from support_ops.config import Settings

DIMENSIONS = 256


def hash_embedding(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) <= 2:  # skip "a", "to", "of" and the like
            continue
        # sha256, not Python's hash(): hash() changes every time Python starts, and the vectors
        # stored in the database must match the ones made for a query later.
        slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIMENSIONS
        vector[slot] += 1.0
    # Scale to length 1, so long sections don't win just for having more words.
    length = math.sqrt(sum(value * value for value in vector))
    return [value / length for value in vector] if length else vector


@lru_cache(maxsize=4)
def _embedding_client(api_key: str) -> OpenAI:
    """Reuse one OpenAI HTTP/TLS pool per key instead of opening a fresh client on every search."""
    return OpenAI(api_key=api_key, timeout=60)


def embed(texts: list[str], settings: Settings) -> list[list[float]]:
    if settings.embedding_model == "hash":
        return [hash_embedding(text) for text in texts]
    client = _embedding_client(settings.openai_api_key)
    response = client.embeddings.create(
        model=settings.embedding_model, input=texts, dimensions=DIMENSIONS
    )
    return [item.embedding for item in response.data]
