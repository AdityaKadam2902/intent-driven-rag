import json
from unittest.mock import patch

R = "web.app.chat.routes"


def _events(response):
    out = []
    for frame in response.text.split("\n\n"):
        if frame.startswith("data: "):
            out.append(json.loads(frame[6:]))
    return out


def _final(answer="Both the **Team Lead** and Vikas Sir approve."):
    return {"type": "final", "intention": "informational", "answer": answer,
            "confidence": "High", "sources": [{"document_title": "WFH Policy", "heading_path": "Approval",
                                               "document_version": "1.0"}], "cache_hit": False}


def _stream(*events):
    return lambda message, history=None: iter(events)


def _post(client, message="who approves wfh", assistant="sop_assistant"):
    return client.post(f"/chat/{assistant}/stream", data={"message": message})


def test_requires_login(client):
    r = client.post("/chat/sop_assistant/stream", data={"message": "hi"}, follow_redirects=False)
    assert r.status_code in (303, 401)


def test_streams_status_tokens_then_final_in_order(logged_in_client):
    events = [{"type": "status", "message": "Searching the SOPs..."},
              {"type": "token", "text": "Both the "}, {"type": "token", "text": "Team Lead."}, _final()]
    with patch(f"{R}.stream_answer", _stream(*events)), patch(f"{R}.get_conversation_history", return_value=[]), \
         patch(f"{R}.append_user_turn"), patch(f"{R}.append_assistant_turn"):
        r = _post(logged_in_client)

    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    got = _events(r)
    assert [e["type"] for e in got] == ["status", "token", "token", "final"]
    assert [e["text"] for e in got if e["type"] == "token"] == ["Both the ", "Team Lead."]


def test_user_turn_saved_first_history_passed_and_final_saved_once(logged_in_client):
    history = [{"role": "assistant", "content": "earlier answer"}]
    calls = []
    with patch(f"{R}.get_conversation_history", return_value=history), \
         patch(f"{R}.append_user_turn", side_effect=lambda *a, **k: calls.append("user")) as user_turn, \
         patch(f"{R}.append_assistant_turn", side_effect=lambda *a, **k: calls.append("assistant")) as asst_turn, \
         patch(f"{R}.stream_answer", side_effect=lambda m, h=None: (calls.append("stream"), iter([_final()]))[1]) as stream:
        _post(logged_in_client, "  what about interns  ")

    assert calls == ["user", "stream", "assistant"]
    assert stream.call_args.args == ("what about interns", history)      # stripped message + prior history
    assert user_turn.call_args.args[2] == "what about interns"
    kw = asst_turn.call_args.kwargs
    assert kw["content"].startswith("Both the") and kw["confidence"] == "High"
    assert kw["intention"] == "informational" and kw["sources"][0]["document_title"] == "WFH Policy"
    assert asst_turn.call_count == 1


def test_final_event_carries_sanitised_markdown_html(logged_in_client):
    """answer_html is inserted with innerHTML in the browser, so it must
    contain no executable markup. Hostile tags are turned into inert
    visible text (the word 'onerror' may remain as text - that's fine);
    what matters is which REAL elements and attributes exist."""
    from html.parser import HTMLParser

    evil = "Hello **bold** <script>alert(1)</script> <img src=x onerror=alert(2)> [x](javascript:alert(3))"
    with patch(f"{R}.get_conversation_history", return_value=[]), patch(f"{R}.append_user_turn"), \
         patch(f"{R}.append_assistant_turn"), patch(f"{R}.stream_answer", _stream(_final(evil))):
        final = _events(_post(logged_in_client))[-1]

    html = final["answer_html"]
    assert "<strong>bold</strong>" in html                 # legitimate formatting kept

    class Collect(HTMLParser):
        def __init__(self):
            super().__init__()
            self.elements = []

        def handle_starttag(self, tag, attrs):
            self.elements.append((tag, dict(attrs)))

    parsed = Collect()
    parsed.feed(html)
    allowed = {"p", "strong", "em", "ul", "ol", "li", "br", "code", "pre", "a"}
    assert {tag for tag, _ in parsed.elements} <= allowed
    for _, attrs in parsed.elements:
        assert not any(name.startswith("on") for name in attrs)               # no event handlers
        assert not str(attrs.get("href", "")).lower().startswith("javascript:")


def test_error_event_is_passed_through_and_nothing_is_saved(logged_in_client):
    with patch(f"{R}.get_conversation_history", return_value=[]), patch(f"{R}.append_user_turn"), \
         patch(f"{R}.append_assistant_turn") as saved, \
         patch(f"{R}.stream_answer", _stream({"type": "error", "message": "Something went wrong."})):
        got = _events(_post(logged_in_client))

    assert got == [{"type": "error", "message": "Something went wrong."}]
    saved.assert_not_called()


def test_failure_saving_the_answer_does_not_lose_the_answer(logged_in_client):
    with patch(f"{R}.get_conversation_history", return_value=[]), patch(f"{R}.append_user_turn"), \
         patch(f"{R}.append_assistant_turn", side_effect=RuntimeError("db down")), \
         patch(f"{R}.stream_answer", _stream(_final())):
        got = _events(_post(logged_in_client))

    assert got[-1]["type"] == "final" and "answer_html" in got[-1]


def test_history_failure_returns_503_json_and_never_starts_the_pipeline(logged_in_client):
    with patch(f"{R}.get_conversation_history", side_effect=RuntimeError("db down")), \
         patch(f"{R}.stream_answer") as stream:
        r = _post(logged_in_client)

    assert r.status_code == 503 and "error" in r.json()
    stream.assert_not_called()


def test_empty_and_whitespace_messages_are_rejected_without_side_effects(logged_in_client):
    """A completely empty field never reaches our code (FastAPI answers
    422 for a missing form value); whitespace-only reaches us and gets
    our 400. The browser blocks both anyway (required + trim)."""
    with patch(f"{R}.append_user_turn") as user_turn, patch(f"{R}.stream_answer") as stream:
        assert _post(logged_in_client, "").status_code == 422
        r = _post(logged_in_client, "   ")
        assert r.status_code == 400 and "error" in r.json()
    user_turn.assert_not_called()
    stream.assert_not_called()


def test_unknown_assistant_is_404(logged_in_client):
    with patch(f"{R}.stream_answer") as stream:
        r = _post(logged_in_client, assistant="nope")
    assert r.status_code == 404
    stream.assert_not_called()


def test_chat_page_has_the_live_chat_hooks_and_keeps_the_plain_form(logged_in_client):
    with patch(f"{R}.get_display_turns", return_value=[]):
        html = logged_in_client.get("/chat/sop_assistant").text

    assert 'id="chat-form"' in html and 'data-stream-url="/chat/sop_assistant/stream"' in html
    assert 'action="/chat/sop_assistant"' in html          # no-JavaScript fallback still posts here
    assert "No messages yet" in html and 'id="chat-input"' in html and 'id="chat-send"' in html
    assert "Thinking..." in html                           # the in-flight state the JS shows


def test_chat_page_includes_dlp_badge_and_span_highlight_hooks(logged_in_client):
    turns = [
        {
            "role": "assistant",
            "content": "Masked token [REDACTED_API_KEY] [1].",
            "confidence": "High",
            "intention": "informational",
            "sources": [
                {
                    "document_title": "Security Policy",
                    "heading_path": "Keys",
                    "version": "1.0",
                    "excerpt": "Store keys in vault. Never expose API keys verbatim.",
                    "matched_span": "Never expose API keys verbatim.",
                }
            ],
        }
    ]
    with patch(f"{R}.get_display_turns", return_value=turns):
        html = logged_in_client.get("/chat/sop_assistant").text

    assert "DLP Redacted" in html
    assert 'class="cite-match"' in html
    assert "Guardrail Blocked" in html
