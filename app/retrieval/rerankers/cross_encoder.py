"""
Local ONNX cross-encoder reranker built on FlashRank.

Runs CPU-only with zero extra LLM API cost (~40MB quantized ONNX model),
solving bi-encoder blind spots where general overview chunks outscore
specific exception/approval rule chunks. Falls back safely to input
ordering if FlashRank or cached model weights are unavailable.
"""
import logging
import threading

from app.config.engine_config import get_engine_config
from app.retrieval.rerankers.base import BaseReranker
from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk

logger = logging.getLogger(__name__)

_ranker_lock = threading.Lock()
_ranker_cache: dict[str, object] = {}


def _get_ranker(model_name: str):
    if model_name in _ranker_cache:
        return _ranker_cache[model_name]
    with _ranker_lock:
        if model_name not in _ranker_cache:
            from flashrank import Ranker

            _ranker_cache[model_name] = Ranker(model_name=model_name)
        return _ranker_cache[model_name]


class FlashRankReranker(BaseReranker):
    def __init__(self, model_name: str | None = None):
        self._model_name = model_name

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not chunks or top_n <= 0:
            return []
        if len(chunks) == 1 or not query.strip():
            return chunks[:top_n]

        model_name = self._model_name or get_engine_config().rerank_model_name
        try:
            from flashrank import RerankRequest

            ranker = _get_ranker(model_name)
            passages = [
                {
                    "id": idx,
                    "text": f"{c.document_title} | {c.heading_path}\n{c.content}",
                }
                for idx, c in enumerate(chunks)
            ]
            results = ranker.rerank(RerankRequest(query=query, passages=passages))
        except Exception as exc:
            logger.warning("Cross-encoder rerank failed (%s); keeping RRF order", exc)
            return chunks[:top_n]

        reranked: list[RetrievedChunk] = []
        for item in results[:top_n]:
            idx = int(item["id"])
            chunk = chunks[idx]
            score = float(item["score"])
            chunk.rerank_score = score
            # Blend cross-encoder confidence gently into combined_score while
            # keeping the RRF retrieval floor meaningful.
            chunk.combined_score = float(0.6 * chunk.combined_score + 0.4 * max(0.0, min(1.0, score)))
            reranked.append(chunk)
        return reranked
