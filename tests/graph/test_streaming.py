import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.graph.nodes.routing.classify_intention import IntentionClassification
from app.graph.streaming import ERROR_MESSAGE, stream_answer
from app.reliability.circuit_breaker import CircuitOpenError
from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk

SYNTH_STREAM = "app.graph.nodes.generation.synthesize.generate_content_stream_safe"
CLASSIFY = "app.graph.nodes.routing.classify_intention.generate_content_safe"
SEARCH = "app.graph.nodes.retrieval.retrieve.hybrid_search"


def _classify(label):
    m = MagicMock()
    m.return_value = MagicMock(parsed=IntentionClassification(intention=label))
    return m


def _chunk(score=0.7):
    return RetrievedChunk(
        chunk_id="1", document_id="1", document_title="WFH Policy", document_version="1.0",
        heading_path="Approval", content="Team Lead and Vikas Sir approve.",
        category="HR", sub_category="WFH", people=[], roles=[], fine_grained_topics=[],
        vector_score=score, text_score=score, combined_score=score,
    )


def _pieces(*texts):
    out = []
    for t in texts:
        c = MagicMock()
        c.text = t
        out.append(c)
    return iter(out)


def _events(question="who approves WFH", history=None):
    return list(stream_answer(question, history))


def test_happy_path_streams_status_then_tokens_then_final():
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, return_value=[_chunk()]), \
         patch(SYNTH_STREAM, return_value=_pieces("Both the ", "Team Lead ", "and Vikas Sir.")):
        events = _events()

    kinds = [e["type"] for e in events]
    assert kinds[0] == "status" and events[0]["message"] == "Understanding your question..."
    assert kinds[-1] == "final"
    assert kinds.count("final") == 1 and "error" not in kinds

    tokens = [e["text"] for e in events if e["type"] == "token"]
    assert tokens == ["Both the ", "Team Lead ", "and Vikas Sir."]
    final = events[-1]
    assert final["answer"] == "".join(tokens)          # final is consistent with the stream
    assert final["confidence"] == "High"
    assert final["intention"] == "informational"
    assert final["sources"][0]["document_title"] == "WFH Policy"
    assert final["cache_hit"] is False

    # tokens only appear after the pipeline reached the writing stage
    first_token = kinds.index("token")
    assert any(e["type"] == "status" and "Writing" in e["message"] for e in events[:first_token])


def test_status_messages_are_in_order_and_not_repeated():
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, return_value=[_chunk()]), \
         patch(SYNTH_STREAM, return_value=_pieces("x")):
        messages = [e["message"] for e in _events() if e["type"] == "status"]
    assert messages == ["Understanding your question...", "Searching the SOPs...",
                        "Reading the most relevant sections...", "Preparing the answer...",
                        "Writing the answer...", "Verifying answer against sources..."]


def test_direct_reply_has_no_tokens_and_a_complete_final_answer():
    with patch(CLASSIFY, _classify("chitchat")):
        events = _events("hi")
    assert [e["type"] for e in events if e["type"] != "status"] == ["final"]
    assert "SOPs" in events[-1]["answer"]


def test_cache_hit_returns_full_answer_in_final_with_no_tokens(monkeypatch):
    cached = {"cache_hit": True, "answer": "cached answer", "confidence": "High", "sources": []}
    monkeypatch.setattr("app.graph.builder.cache_lookup", lambda state: cached)
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH) as search:
        events = _events()
    assert not any(e["type"] == "token" for e in events)
    assert events[-1]["answer"] == "cached answer" and events[-1]["cache_hit"] is True
    search.assert_not_called()


def test_gemini_breaker_open_falls_back_to_sources_without_tokens():
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, return_value=[_chunk()]), \
         patch(SYNTH_STREAM, side_effect=CircuitOpenError("open")):
        events = _events()
    assert not any(e["type"] == "token" for e in events)
    final = events[-1]
    assert final["type"] == "final" and final["confidence"] == "Low"
    assert "trouble generating" in final["answer"] and "WFH Policy" in final["answer"]


def test_raw_api_failure_when_opening_the_stream_also_falls_back():
    """Before the breaker has tripped, a 429 arrives as a plain exception."""
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, return_value=[_chunk()]), \
         patch(SYNTH_STREAM, side_effect=RuntimeError("429")):
        events = _events()
    assert events[-1]["type"] == "final" and "trouble generating" in events[-1]["answer"]


def test_failure_mid_stream_keeps_partial_text_marks_it_cut_off_and_low_confidence():
    def broken():
        yield MagicMock(text="Both the Team ")
        raise ConnectionError("dropped")
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, return_value=[_chunk()]), \
         patch(SYNTH_STREAM, return_value=broken()):
        events = _events()
    assert [e["text"] for e in events if e["type"] == "token"] == ["Both the Team "]
    final = events[-1]
    assert final["type"] == "final" and final["confidence"] == "Low"
    assert final["answer"].startswith("Both the Team ") and "cut off" in final["answer"]


def test_mid_stream_failure_with_no_text_yet_uses_the_normal_fallback():
    def broken():
        raise ConnectionError("dropped")
        yield
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, return_value=[_chunk()]), \
         patch(SYNTH_STREAM, return_value=broken()):
        events = _events()
    assert "trouble generating" in events[-1]["answer"]


def test_unexpected_pipeline_error_ends_with_an_error_event_and_never_raises():
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, side_effect=RuntimeError("boom")):
        events = _events()          # must not raise
    assert events[-1] == {"type": "error", "message": ERROR_MESSAGE}
    assert not any(e["type"] == "final" for e in events)


def test_follow_up_history_reaches_the_pipeline():
    resolve = MagicMock()
    resolve.return_value = MagicMock(parsed=MagicMock(resolved_query="WFH policy for interns?"))
    with patch(CLASSIFY, _classify("follow_up")), \
         patch("app.graph.nodes.retrieval.resolve_follow_up.generate_content_safe", resolve), \
         patch(SEARCH, return_value=[_chunk()]) as search, patch(SYNTH_STREAM, return_value=_pieces("ok")):
        events = _events("what about interns", [{"role": "assistant", "content": "WFH needs approval."}])
    assert events[-1]["type"] == "final"
    assert search.call_args[0][0] == "WFH policy for interns?"


def test_non_streaming_invoke_is_unchanged_and_ignores_the_writer():
    """synthesize() running under plain invoke() must not need a
    streaming context (the writer is a no-op there)."""
    from app.graph.builder import build_graph
    resp = MagicMock(text="plain answer")
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, return_value=[_chunk()]), \
         patch("app.graph.nodes.generation.synthesize.generate_content_safe", return_value=resp):
        result = build_graph().invoke({"user_message": "q"})
    assert result["answer"] == "plain answer"


def test_stream_answer_records_pipeline_node_timings():
    from app.observability.metrics import render_prometheus, reset_metrics

    reset_metrics()
    with patch(CLASSIFY, _classify("informational")), patch(SEARCH, return_value=[_chunk()]), \
         patch(SYNTH_STREAM, return_value=_pieces("Both approve.")):
        _events()

    text = render_prometheus()
    assert 'node="classify_intention"' in text
    assert "veripolicy_pipeline_node_duration_ms_count" in text
    assert "veripolicy_pipeline_duration_ms" in text
