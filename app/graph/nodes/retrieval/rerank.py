"""
Rerank node - narrows top retrieved candidates down to `rerank_top_n` using
a local ONNX cross-encoder (FlashRank) when a query is present and
`enable_cross_encoder_rerank` is enabled.
"""
from app.config.engine_config import get_engine_config
from app.graph.state import GraphState
from app.retrieval.rerankers.cross_encoder import FlashRankReranker

_default_reranker = FlashRankReranker()


def rerank(state: GraphState) -> dict:
    chunks = state.get("retrieved_chunks", [])
    if not chunks:
        return {"retrieved_chunks": []}

    config = get_engine_config()
    top_n = config.rerank_top_n
    query = (state.get("resolved_query") or state.get("user_message") or "").strip()

    if not config.enable_cross_encoder_rerank or not query or len(chunks) <= 1:
        return {"retrieved_chunks": chunks[:top_n]}

    reranked = _default_reranker.rerank(query=query, chunks=chunks, top_n=top_n)
    return {"retrieved_chunks": reranked}
