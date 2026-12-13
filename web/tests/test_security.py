import io
from unittest.mock import patch

from fastapi.testclient import TestClient

from web.app.auth.passwords import hash_password, verify_password
from web.app.config import get_settings
from web.app.main import app


def test_scrypt_password_hashing_and_verification():
    h1 = hash_password("StrongPass!123")
    h2 = hash_password("StrongPass!123")
    assert h1.startswith("scrypt$")
    assert h1 != h2  # unique random salt per hash
    assert verify_password("StrongPass!123", h1) is True
    assert verify_password("WrongPass", h1) is False
    assert verify_password("StrongPass!123", "malformed") is False


def _client_with_role(role: str) -> TestClient:
    c = TestClient(app)
    with patch("web.app.auth.routes.authenticate_user", return_value={"id": 1, "username": "u1", "role": role}), \
         patch("web.app.auth.routes.get_connection") as mock_conn:
        mock_conn.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = {"id": 1}
        c.post("/login", data={"username": "u1", "password": "pw"})
    return c


def test_rbac_blocks_employee_and_intern_from_document_mutations():
    for role in ("employee", "intern"):
        c = _client_with_role(role)
        upload = {"files": ("p.txt", io.BytesIO(b"hello"), "text/plain")}
        assert c.post("/documents/sop_assistant/upload", files=upload).status_code == 403
        assert c.post("/documents/sop_assistant/ingest").status_code == 403
        assert c.post("/documents/sop_assistant/toggle", data={"title": "X", "status": "Published", "is_active": "Active"}).status_code == 403
        assert c.post("/documents/sop_assistant/delete", data={"title": "X"}).status_code == 403


def test_rbac_manager_cannot_delete_but_admin_can():
    mgr = _client_with_role("manager")
    assert mgr.post("/documents/sop_assistant/delete", data={"title": "X"}).status_code == 403

    adm = _client_with_role("admin")
    with patch("web.app.documents.routes.delete_document", return_value=True) as mock_del:
        resp = adm.post("/documents/sop_assistant/delete", data={"title": "X"}, follow_redirects=False)
    assert resp.status_code == 303
    mock_del.assert_called_once_with(title="X")


def test_record_admin_action_is_gated_and_shaped(monkeypatch):
    from web.app.auth import audit

    captured = {}
    monkeypatch.setattr(audit, "record_audit_event", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(get_settings(), "AUDIT_ADMIN_ACTIONS", True)

    audit.record_admin_action(
        user_id="u1", user_role="admin", action="document.delete", target="X"
    )
    assert captured["intention"] == "document.delete"
    assert "X" in captured["query_preview"]
    assert captured["user_id"] == "u1"
    assert captured["user_role"] == "admin"

    captured.clear()
    monkeypatch.setattr(get_settings(), "AUDIT_ADMIN_ACTIONS", False)
    audit.record_admin_action(user_id="u1", user_role="admin", action="x")
    assert captured == {}


def test_security_headers_are_set_on_every_response(client):
    resp = client.get("/health")
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert "content-security-policy" in resp.headers
    assert "default-src 'self'" in resp.headers["content-security-policy"]
    assert "strict-transport-security" not in resp.headers


def test_hsts_header_added_in_production(client, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "APP_ENV", "production")
    resp = client.get("/health")
    assert "strict-transport-security" in resp.headers


def test_deactivated_user_session_is_invalidated(client_with_role, monkeypatch):
    c = client_with_role("admin")
    monkeypatch.setattr(get_settings(), "SESSION_REVALIDATE", True)
    monkeypatch.setattr(
        "web.app.dependencies.get_user_record",
        lambda username: {"username": username, "role": "admin", "is_active": False},
    )
    resp = c.get("/documents/sop_assistant", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/login"


def test_demoted_admin_loses_privileged_access(client_with_role, monkeypatch):
    c = client_with_role("admin")
    monkeypatch.setattr(get_settings(), "SESSION_REVALIDATE", True)
    monkeypatch.setattr(
        "web.app.dependencies.get_user_record",
        lambda username: {"username": username, "role": "employee", "is_active": True},
    )
    resp = c.get("/admin")
    assert resp.status_code == 403


def test_csrf_enforced_when_enabled(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "CSRF_ENABLED", True)

    c = TestClient(app)
    c.post("/login", data={"username": "testuser", "password": "testpass"})

    # Missing CSRF token -> 403
    r_missing = c.post("/chat/sop_assistant/clear")
    assert r_missing.status_code == 403

    # Forged CSRF token -> 403
    r_bad = c.post("/chat/sop_assistant/clear", data={"csrf_token": "forged-token"})
    assert r_bad.status_code == 403

    # Valid token rendered in HTML form -> 303
    with patch("web.app.chat.routes.get_display_turns", return_value=[]):
        page = c.get("/chat/sop_assistant").text
    marker = 'name="csrf_token" value="'
    idx = page.index(marker) + len(marker)
    token = page[idx : page.index('"', idx)]

    with patch("web.app.chat.routes.clear_history"), \
         patch("web.app.chat.routes.get_display_turns", return_value=[]):
        r_ok = c.post(
            "/chat/sop_assistant/clear",
            data={"csrf_token": token},
            follow_redirects=False,
        )
    assert r_ok.status_code == 303
