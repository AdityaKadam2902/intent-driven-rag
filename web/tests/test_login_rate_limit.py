from unittest.mock import patch

from fastapi.testclient import TestClient

from web.app.auth import rate_limit
from web.app.config import get_settings
from web.app.main import app


def _reset(monkeypatch, **settings_overrides):
    rate_limit.reset_all()
    settings = get_settings()
    for key, value in settings_overrides.items():
        monkeypatch.setattr(settings, key, value)


def test_limiter_locks_after_threshold_and_expires(monkeypatch):
    _reset(
        monkeypatch,
        LOGIN_MAX_ATTEMPTS=2,
        LOGIN_WINDOW_SECONDS=300,
        LOGIN_LOCKOUT_SECONDS=100,
    )
    now = [1000.0]
    monkeypatch.setattr(rate_limit, "_clock", lambda: now[0])

    rate_limit.register_failure("k")
    assert rate_limit.is_locked("k") == (False, 0)

    rate_limit.register_failure("k")
    locked, retry = rate_limit.is_locked("k")
    assert locked is True
    assert retry > 0

    now[0] += 101
    assert rate_limit.is_locked("k") == (False, 0)
    rate_limit.reset_all()


def test_successful_login_resets_failure_counter(monkeypatch):
    _reset(monkeypatch, LOGIN_MAX_ATTEMPTS=3)
    rate_limit.register_failure("k")
    rate_limit.register_failure("k")
    rate_limit.reset("k")
    assert rate_limit.is_locked("k") == (False, 0)
    rate_limit.reset_all()


def test_login_endpoint_returns_429_after_repeated_failures(monkeypatch):
    _reset(
        monkeypatch,
        LOGIN_MAX_ATTEMPTS=2,
        LOGIN_WINDOW_SECONDS=300,
        LOGIN_LOCKOUT_SECONDS=120,
    )
    client = TestClient(app)
    with patch("web.app.auth.routes.authenticate_user", return_value=None), patch(
        "web.app.auth.routes.get_connection"
    ) as mock_conn:
        mock_conn.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = {
            "id": 1
        }
        first = client.post("/login", data={"username": "victim", "password": "bad"})
        second = client.post("/login", data={"username": "victim", "password": "bad"})
        third = client.post("/login", data={"username": "victim", "password": "bad"})

    assert first.status_code == 401
    assert second.status_code == 401
    assert third.status_code == 429
    assert "Too many failed attempts" in third.text
    rate_limit.reset_all()
