from unittest.mock import patch

from app.graph.nodes.cache.cache_lookup import _extract_query_entities
from app.graph.nodes.routing.classify_intention import classify_intention
from app.graph.nodes.verification.verify_answer import verify_answer
from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk


def _chunk(score: float = 0.75, rerank_score: float | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="1",
        document_id="1",
        document_title="WFH Policy",
        document_version="1.0",
        heading_path="Approval",
        content="WFH requests must be reviewed by Team Lead and approved by Vikas Sir.",
        category="HR",
        sub_category="WFH",
        people=["Vikas Sir"],
        roles=["Team Lead"],
        fine_grained_topics=["approval"],
        vector_score=score,
        text_score=score,
        combined_score=score,
        rerank_score=rerank_score,
    )


def test_verify_answer_skips_llm_when_high_confidence_and_cited():
    with patch("app.graph.nodes.verification.verify_answer.generate_content_safe") as mock_llm:
        res = verify_answer({
            "user_message": "Who approves WFH?",
            "retrieved_chunks": [_chunk(score=0.65, rerank_score=0.92)],
            "answer": "Team Lead and Vikas Sir approve WFH [1].",
            "confidence": "High",
        })

    assert res["verification_passed"] is True
    assert res["confidence"] == "High"
    mock_llm.assert_not_called()


def test_verify_answer_calls_llm_when_uncited_or_low_rerank():
    with patch("app.graph.nodes.verification.verify_answer.generate_content_safe") as mock_llm:
        mock_llm.side_effect = RuntimeError("checked llm")
        res = verify_answer({
            "user_message": "Who approves WFH?",
            "retrieved_chunks": [_chunk(score=0.65, rerank_score=0.55)],
            "answer": "Team Lead and Vikas Sir approve WFH [1].",
            "confidence": "High",
        })

    mock_llm.assert_called_once()
    assert res["confidence"] == "Medium"


def test_classify_intention_chitchat_fastpath_skips_llm():
    with patch("app.graph.nodes.routing.classify_intention.generate_content_safe") as mock_llm:
        for msg in ("Hi!", "Hello there", "thanks a lot!", "Goodbye"):
            res = classify_intention({"user_message": msg})
            assert res == {"intention": "chitchat"}

    mock_llm.assert_not_called()


def test_deterministic_query_entities_distinguish_qualifiers_and_roles():
    with patch("app.ingestion.processors.entity_tagger.tag_entities") as mock_tag:
        primary = _extract_query_entities("How many weeks is Primary Caregiver Parental Leave?")
        secondary = _extract_query_entities("How many weeks is Secondary Caregiver Parental Leave?")
        tier1 = _extract_query_entities("Nightly hotel cap for Manager in Tier-1 Metro?")
        std_city = _extract_query_entities("Nightly hotel cap for Manager in Standard City?")

    mock_tag.assert_not_called()
    assert primary != secondary
    assert "primary" in primary["topics"]
    assert "secondary" in secondary["topics"]
    assert tier1 != std_city
    assert "1" not in tier1["topics"]
    assert "tier-1" in tier1["topics"]
    assert "standard city" in std_city["topics"]
