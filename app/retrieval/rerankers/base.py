"""
Reranker interface - decouples second-pass semantic reranking from the
graph node so local ONNX models (FlashRank) or API rerankers can swap
cleanly.
"""
from abc import ABC, abstractmethod

from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk


class BaseReranker(ABC):
    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: int,
    ) -> list[RetrievedChunk]:
        """Re-orders `chunks` by relevance to `query` and returns top `top_n`."""
        raise NotImplementedError
