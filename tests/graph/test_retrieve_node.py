import os
import sys
from unittest.mock import patch

import pytest
import psycopg2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.graph.nodes.retrieval.retrieve import retrieve
from app.retrieval.retrievers.fact_retriever import RetrievedFact
from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk


@pytest.fixture(autouse=True)
def _stub_fact_search(monkeypatch):
    monkeypatch.setattr("app.graph.nodes.retrieval.retrieve.search_facts", lambda *a, **k: [])


def _fake_chunk(title="Doc"):
    return RetrievedChunk(
        chunk_id="1", document_id="1", document_title=title, document_version="1.0",
        heading_path="H", content="c", category=None, sub_category=None,
        people=[], roles=[], fine_grained_topics=[],
        vector_score=0.5, text_score=0.5, combined_score=0.5,
    )


@patch("app.graph.nodes.retrieval.retrieve.hybrid_search")
def test_uses_user_message_when_no_resolved_query(mock_search):
    mock_search.return_value = [_fake_chunk()]

    retrieve({"user_message": "what is the WFH policy"})

    args, _kwargs = mock_search.call_args
    assert args[0] == "what is the WFH policy"


@patch("app.graph.nodes.retrieval.retrieve.hybrid_search")
def test_uses_resolved_query_when_present(mock_search):
    mock_search.return_value = [_fake_chunk()]

    retrieve({
        "user_message": "what about for interns",
        "resolved_query": "what is the WFH policy for interns",
    })

    args, _kwargs = mock_search.call_args
    assert args[0] == "what is the WFH policy for interns"


@patch("app.graph.nodes.retrieval.retrieve.hybrid_search")
def test_returns_chunks_in_state(mock_search):
    chunks = [_fake_chunk("A"), _fake_chunk("B")]
    mock_search.return_value = chunks

    result = retrieve({"user_message": "test"})

    assert result == {"retrieved_chunks": chunks}


@patch("app.graph.nodes.retrieval.retrieve.hybrid_search")
def test_requests_top_20(mock_search):
    mock_search.return_value = []

    retrieve({"user_message": "test"})

    _, kwargs = mock_search.call_args
    assert kwargs["limit"] == 20


@patch("app.graph.nodes.retrieval.retrieve.hybrid_search")
def test_reuses_the_embedding_computed_by_cache_lookup(mock_search):
    mock_search.return_value = []
    retrieve({"user_message": "q", "_cache_query_embedding": [0.5, 0.5]})
    assert mock_search.call_args.kwargs["query_vector"] == [0.5, 0.5]


@patch("app.graph.nodes.retrieval.retrieve.hybrid_search")
def test_without_a_stashed_embedding_hybrid_search_embeds_for_itself(mock_search):
    mock_search.return_value = []
    retrieve({"user_message": "q"})
    assert mock_search.call_args.kwargs["query_vector"] is None


@patch("app.graph.nodes.retrieval.retrieve.search_facts")
@patch("app.graph.nodes.retrieval.retrieve.hybrid_search")
def test_passes_query_entities_and_includes_retrieved_facts(mock_search, mock_facts):
    mock_search.return_value = [_fake_chunk()]
    fact = RetrievedFact(
        fact_id="f1",
        document_id="d1",
        document_title="WFH Policy",
        document_version="1.0",
        policy="wfh_approver",
        value="Team Lead and Vikas Sir",
        condition="Both required",
        source_heading="Approvals",
        score=0.9,
    )
    mock_facts.return_value = [fact]
    entities = {"people": ["Vikas Sir"], "roles": ["Team Lead"], "topics": ["approval"]}

    result = retrieve({"user_message": "who approves wfh", "_cache_query_entities": entities})

    assert mock_search.call_args.kwargs["query_entities"] == entities
    assert result["retrieved_facts"] == [fact]


@patch("app.graph.nodes.retrieval.retrieve.hybrid_search")
def test_db_failure_degrades_gracefully(mock_search):
    mock_search.side_effect = psycopg2.OperationalError("db down")

    result = retrieve({"user_message": "q"})

    assert result == {
        "retrieved_chunks": [],
        "retrieved_facts": [],
        "db_unavailable": True,
    }
    mock_search.assert_called_once()
