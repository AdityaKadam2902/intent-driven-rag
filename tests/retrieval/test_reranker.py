from unittest.mock import MagicMock, patch

from app.graph.nodes.retrieval.rerank import rerank
from app.retrieval.rerankers.cross_encoder import FlashRankReranker
from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk


def _chunk(idx: int, content: str, score: float = 0.6):
    return RetrievedChunk(
        chunk_id=str(idx),
        document_id="1",
        document_title="WFH Policy",
        document_version="1.0",
        heading_path=f"Section {idx}",
        content=content,
        category="HR",
        sub_category="WFH",
        people=[],
        roles=[],
        fine_grained_topics=[],
        vector_score=score,
        text_score=score,
        combined_score=score,
    )


def test_flashrank_reranker_reorders_by_cross_encoder_score():
    chunks = [
        _chunk(0, "General overview of remote policy.", score=0.75),
        _chunk(1, "Sick intern exception requires management approval.", score=0.55),
    ]
    fake_ranker = MagicMock()
    fake_ranker.rerank.return_value = [
        {"id": 1, "score": 0.95},
        {"id": 0, "score": 0.25},
    ]

    with patch("app.retrieval.rerankers.cross_encoder._get_ranker", return_value=fake_ranker):
        reranked = FlashRankReranker().rerank("sick intern exception", chunks, top_n=2)

    assert [c.chunk_id for c in reranked] == ["1", "0"]
    assert reranked[0].rerank_score == 0.95
    assert reranked[1].rerank_score == 0.25


def test_flashrank_reranker_falls_back_gracefully_on_error():
    chunks = [_chunk(0, "First"), _chunk(1, "Second"), _chunk(2, "Third")]

    with patch(
        "app.retrieval.rerankers.cross_encoder._get_ranker",
        side_effect=RuntimeError("model missing"),
    ):
        reranked = FlashRankReranker().rerank("query", chunks, top_n=2)

    assert [c.chunk_id for c in reranked] == ["0", "1"]


def test_rerank_node_uses_cross_encoder_when_query_present():
    chunks = [_chunk(0, "Overview"), _chunk(1, "Exact rule")]
    with patch(
        "app.graph.nodes.retrieval.rerank._default_reranker.rerank",
        return_value=[chunks[1]],
    ) as mock_rerank:
        res = rerank({"user_message": "exact rule", "retrieved_chunks": chunks})

    mock_rerank.assert_called_once()
    assert res["retrieved_chunks"] == [chunks[1]]
