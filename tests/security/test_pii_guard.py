from unittest.mock import MagicMock, patch

from app.graph.nodes.cache.cache_write import cache_write
from app.graph.nodes.generation.synthesize import synthesize
from app.graph.nodes.routing.guardrail import check_guardrail
from app.graph.nodes.verification.verify_answer import verify_answer
from app.observability.metrics import metrics_snapshot, reset_metrics
from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk
from app.security.pii_guard import scan_and_redact


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="1",
        document_id="1",
        document_title="Security Policy",
        document_version="1.0",
        heading_path="Access",
        content="API keys must rotate every 90 calendar days via Secrets Vault.",
        category="Security",
        sub_category="Access",
        people=[],
        roles=[],
        fine_grained_topics=[],
        vector_score=0.9,
        text_score=0.9,
        combined_score=0.9,
        rerank_score=0.9,
    )


def test_redacts_api_keys_private_keys_db_uris_ssns_and_luhn_cards():
    reset_metrics()
    # Synthetic non-real secret shapes + test Luhn card + valid-format non-existent SSN
    raw = (
        "Key=AIzaSyDummyTestKey1234567890123456789012 "
        "AWS=AKIAIOSFODNN7EXAMPLE "
        "GH=ghp_1234567890abcdef1234567890abcdef1234 "
        "URI=postgresql://postgres:secretpass123@db.internal:5432/app "
        "SSN=123-45-6789 "
        "CARD=4111-1111-1111-1111 "
        "PEM=-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK\n-----END RSA PRIVATE KEY-----"
    )
    res = scan_and_redact(raw, stage="unit_test")

    assert res.modified is True
    assert res.has_secrets is True
    assert res.has_pii is True
    assert "[REDACTED_API_KEY]" in res.sanitized_text
    assert "[REDACTED_AWS_KEY]" in res.sanitized_text
    assert "[REDACTED_GITHUB_TOKEN]" in res.sanitized_text
    assert "[REDACTED_DB_URI]" in res.sanitized_text
    assert "[REDACTED_SSN]" in res.sanitized_text
    assert "[REDACTED_CARD]" in res.sanitized_text
    assert "[REDACTED_PRIVATE_KEY]" in res.sanitized_text
    assert "secretpass123" not in res.sanitized_text
    assert "123-45-6789" not in res.sanitized_text
    assert "4111-1111-1111-1111" not in res.sanitized_text

    snap = metrics_snapshot()
    dlp_counters = [c for c in snap["counters"] if c["name"] == "veripolicy_dlp_redactions_total"]
    assert len(dlp_counters) >= 6


def test_no_false_positives_on_sop_numbers_budgets_or_non_luhn_ids():
    benign = (
        "Vendor contract ACV $25,000 requires CFO review; SLA 48 hours; SEV-1 ack 15 minutes; "
        "ticket 1234-5678-9012-3456 and 900-12-3456 are harmless."
    )
    res = scan_and_redact(benign, stage="unit_test")
    assert res.modified is False
    assert res.sanitized_text == benign


def test_ingress_guardrail_redacts_secrets_and_cache_write_skips_dlp_states():
    guard_out = check_guardrail(
        {
            "user_message": "Is AIzaSyDummyTestKey1234567890123456789012 allowed for staging?",
            "conversation_history": [
                {"role": "user", "content": "My SSN is 123-45-6789, check medical leave."}
            ],
        }
    )
    assert guard_out["guardrail_blocked"] is False
    assert guard_out["dlp_redacted"] is True
    assert "[REDACTED_API_KEY]" in guard_out["user_message"]
    assert "[REDACTED_SSN]" in guard_out["conversation_history"][0]["content"]

    with patch("app.graph.nodes.cache.cache_write.set_layer0") as mock_l0, \
         patch("app.graph.nodes.cache.cache_write.set_layer1") as mock_l1:
        cache_write({
            "user_message": "clean question",
            "answer": "Safe answer",
            "confidence": "High",
            "dlp_redacted": True,
            "_cache_document_versions": {"Security Policy": "1.0"},
        })
    mock_l0.assert_not_called()
    mock_l1.assert_not_called()


def test_synthesize_and_verify_answer_scrub_egress_secrets():
    with patch(
        "app.graph.nodes.generation.synthesize.generate_content_safe",
        return_value=MagicMock(text="Rotate key ghp_1234567890abcdef1234567890abcdef1234 via Secrets Vault [1]."),
    ):
        synth_out = synthesize({"user_message": "API key rule?", "retrieved_chunks": [_sample_chunk()]})

    assert "[REDACTED_GITHUB_TOKEN]" in synth_out["answer"]
    assert synth_out["dlp_redacted"] is True

    ver_out = verify_answer({
        "user_message": "API key rule?",
        "retrieved_chunks": [_sample_chunk()],
        "answer": "Secret is AKIAIOSFODNN7EXAMPLE [1].",
        "confidence": "High",
    })
    assert "[REDACTED_AWS_KEY]" in ver_out["answer"]
    assert ver_out["dlp_redacted"] is True
