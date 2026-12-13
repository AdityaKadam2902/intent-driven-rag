"""
Embedding generation - turns chunk text and queries into vectors.

Uses gemini-embedding-001 (GA) with task-type pairing:
  - RETRIEVAL_DOCUMENT for stored chunks (supports batched calls)
  - RETRIEVAL_QUERY for user questions
All calls go through the shared Gemini circuit breaker.
"""
import time

from google.genai import types

from app.config.engine_config import get_engine_config
from app.llm.gemini import get_client, with_gemini_breaker
from app.observability.metrics import record_llm_call

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768


def embed_document_chunk(text: str) -> list[float]:
    """Embed a single chunk of SOP content for STORAGE."""
    client = get_client()
    record_llm_call("gemini", "embed")
    response = with_gemini_breaker(
        client.models.embed_content,
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIMENSIONS,
        ),
    )
    return response.embeddings[0].values


def embed_document_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch of chunk texts in one Gemini API call."""
    if not texts:
        return []
    client = get_client()
    record_llm_call("gemini", "embed")
    response = with_gemini_breaker(
        client.models.embed_content,
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=EMBEDDING_DIMENSIONS,
        ),
    )
    return [emb.values for emb in response.embeddings]


def embed_query(text: str) -> list[float]:
    """Embed a user's question at query time."""
    client = get_client()
    record_llm_call("gemini", "embed")
    response = with_gemini_breaker(
        client.models.embed_content,
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=EMBEDDING_DIMENSIONS,
        ),
    )
    return response.embeddings[0].values


def embed_chunks(chunks, batch_size: int | None = None) -> dict[int, list[float]]:
    """Embed every chunk of a document in batches, keyed by chunk_index."""
    config = get_engine_config()
    size = max(1, config.embedding_batch_size if batch_size is None else batch_size)
    pacing = config.ingestion_call_pacing_seconds

    results: dict[int, list[float]] = {}
    batch_starts = range(0, len(chunks), size)
    for batch_num, start in enumerate(batch_starts):
        if batch_num > 0:
            time.sleep(pacing)
        batch = chunks[start : start + size]
        if len(batch) == 1:
            results[batch[0].chunk_index] = embed_document_chunk(batch[0].content)
        else:
            vectors = embed_document_batch([c.content for c in batch])
            for chunk, vec in zip(batch, vectors):
                results[chunk.chunk_index] = vec
    return results
