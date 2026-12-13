from unittest.mock import patch

from app.cache.metrics import get_cache_metrics
from app.graph.nodes.cache.cache_precheck import cache_precheck
from app.graph.streaming import strip_internal_state


def test_precheck_skips_when_conversation_history_present():
    with patch("app.graph.nodes.cache.cache_precheck.get_all_document_versions") as mock_v, \
         patch("app.graph.nodes.cache.cache_precheck.get_layer0_payload") as mock_p:
        res = cache_precheck({
            "user_message": "what about for interns?",
            "conversation_history": [{"role": "user", "content": "who approves WFH?"}],
        })
    assert res == {"cache_hit": False}
    mock_v.assert_not_called()
    mock_p.assert_not_called()


def test_precheck_miss_skips_version_query():
    with patch("app.graph.nodes.cache.cache_precheck.get_layer0_payload", return_value=None), \
         patch("app.graph.nodes.cache.cache_precheck.get_all_document_versions") as mock_v:
        res = cache_precheck({"user_message": "never seen before"})
    assert res == {"cache_hit": False}
    mock_v.assert_not_called()


def test_precheck_hit_records_metrics_and_returns_answer():
    metrics = get_cache_metrics()
    metrics.reset()
    cached = {"answer": "Both approve.", "confidence": "High", "sources": []}
    payload = {"response": cached}
    with patch("app.graph.nodes.cache.cache_precheck.get_layer0_payload", return_value=payload), \
         patch("app.graph.nodes.cache.cache_precheck.get_all_document_versions", return_value={"WFH": "1.0"}), \
         patch("app.graph.nodes.cache.cache_precheck.layer0_payload_is_valid", return_value=True):
        res = cache_precheck({"user_message": "who approves WFH?"})

    assert res["cache_hit"] is True
    assert res["answer"] == "Both approve."
    snap = metrics.snapshot()
    assert snap["l0_precheck_hits"] == 1
    assert snap["estimated_llm_calls_saved"] >= 4
    metrics.reset()


def test_precheck_stale_payload_returns_versions_for_cache_write():
    payload = {"response": {"answer": "Old answer", "confidence": "High", "sources": []}}
    with patch("app.graph.nodes.cache.cache_precheck.get_layer0_payload", return_value=payload), \
         patch("app.graph.nodes.cache.cache_precheck.get_all_document_versions", return_value={"WFH": "2.0"}), \
         patch("app.graph.nodes.cache.cache_precheck.layer0_payload_is_valid", return_value=False):
        res = cache_precheck({"user_message": "who approves WFH?"})

    assert res == {"cache_hit": False, "_cache_document_versions": {"WFH": "2.0"}}


def test_strip_internal_state_hides_private_cache_fields():
    clean = strip_internal_state({
        "answer": "ok",
        "confidence": "High",
        "_cache_query_embedding": [0.1, 0.2],
        "_cache_document_versions": {"A": "1.0"},
    })
    assert clean == {"answer": "ok", "confidence": "High"}
