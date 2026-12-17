"""
Tests for Phase 6 /metrics, /admin dashboard, feedback submission & export,
document facts/status JSON endpoints, and clickable citation rendering.
"""
from unittest.mock import patch

from web.app.templating import render_markdown


def test_metrics_prometheus_exposition(client):
    with patch("web.app.main.feedback_summary", return_value={"up": 3, "down": 1, "total": 4}):
        resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "veripolicy_cache_hits_total" in resp.text
    assert 'veripolicy_feedback_total{rating="up"} 3' in resp.text
    assert 'veripolicy_circuit_breaker_state{breaker="gemini"}' in resp.text


def test_admin_requires_auth_and_role(client, logged_in_client):
    anon = client.get("/admin", follow_redirects=False)
    assert anon.status_code == 303
    assert anon.headers["location"] == "/login"

    # Simulate employee role on session
    with patch("web.app.dependencies.current_role", return_value="employee"):
        forbidden = logged_in_client.get("/admin", follow_redirects=False)
        assert forbidden.status_code == 403

    with (
        patch("web.app.admin.routes.get_recent_audit_logs", return_value=[]),
        patch("web.app.admin.routes.feedback_summary", return_value={"up": 2, "down": 0, "total": 2}),
        patch("web.app.admin.routes.list_feedback", return_value=[]),
    ):
        ok = logged_in_client.get("/admin")
        assert ok.status_code == 200
        assert "Analytics" in ok.text
        assert "Circuit Breakers" in ok.text


def test_admin_feedback_export(logged_in_client):
    with patch(
        "web.app.admin.routes.export_feedback_golden",
        return_value={"version": "feedback_export", "cases": [{"id": "feedback_1", "question": "q?"}]},
    ):
        resp = logged_in_client.get("/admin/feedback/export")
    assert resp.status_code == 200
    assert resp.json()["cases"][0]["id"] == "feedback_1"


def test_chat_feedback_endpoint(logged_in_client):
    bad = logged_in_client.post("/chat/sop_assistant/feedback", data={"rating": "invalid"})
    assert bad.status_code == 400

    with patch("web.app.chat.routes.record_feedback", return_value=42) as mock_rec:
        good = logged_in_client.post(
            "/chat/sop_assistant/feedback",
            data={
                "rating": "down",
                "trace_id": "t-123",
                "question": "Can interns WFH?",
                "answer_preview": "No [1].",
                "note": "Missing exception rule",
            },
        )
    assert good.status_code == 200
    assert good.json() == {"ok": True, "id": 42, "rating": "down"}
    assert mock_rec.called


def test_documents_status_and_facts_json(logged_in_client):
    with patch("web.app.documents.routes.get_latest_run", return_value={"status": "succeeded", "files_processed": 4}):
        r_status = logged_in_client.get("/documents/sop_assistant/status")
    assert r_status.status_code == 200
    assert r_status.json()["latest_run"]["status"] == "succeeded"

    with patch(
        "web.app.documents.routes.is_document_visible", return_value=True
    ), patch(
        "web.app.documents.routes.get_facts_for_document",
        return_value=[{"policy": "PTO", "value": "20 days", "condition": "Full-time", "source_heading": "Quotas"}],
    ):
        r_facts = logged_in_client.get("/documents/sop_assistant/facts?title=Enterprise+Leave")
    assert r_facts.status_code == 200
    assert r_facts.json()["facts"][0]["value"] == "20 days"


def test_render_markdown_creates_safe_citation_pills():
    html = str(render_markdown("Employees receive **20 days** [1] <script>alert(1)</script>"))
    assert 'class="cite-pill"' in html
    assert 'data-cite="1"' in html
    assert "<strong>20 days</strong>" in html
    assert "<script" not in html


def test_admin_renders_security_telemetry_and_redteam_summary(logged_in_client):
    from app.observability.metrics import record_dlp_redaction, record_guardrail_block

    record_guardrail_block("input_query", "instruction_override")
    record_dlp_redaction("ingress", "gemini_api_key")

    with (
        patch("web.app.admin.routes.get_recent_audit_logs", return_value=[]),
        patch("web.app.admin.routes.feedback_summary", return_value={"up": 1, "down": 0, "total": 1}),
        patch("web.app.admin.routes.list_feedback", return_value=[]),
    ):
        resp = logged_in_client.get("/admin")

    assert resp.status_code == 200
    assert "Security &amp; DLP Guardrails" in resp.text
    assert "1 / 1" in resp.text
    assert "OWASP LLM Top 10 Adversarial Red-Team Proof" in resp.text
    assert "Live End-to-End Accuracy" in resp.text


def test_highlight_span_safely_escapes_and_marks_matched_span():
    from web.app.templating import highlight_span

    html = str(
        highlight_span(
            "PTO is 20 days. <b>Annual carryover cap is 5 days.</b>",
            "<b>Annual carryover cap is 5 days.</b>",
        )
    )
    assert '<mark class="cite-match">' in html
    assert "<b>" not in html
    assert "&lt;b&gt;" in html
