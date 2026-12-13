from unittest.mock import MagicMock, patch

from web.app.config import Settings


def test_health_endpoint_returns_ok(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "service" in body


def test_ready_returns_200_when_postgres_ok_even_if_redis_down(client):
    mock_redis = MagicMock()
    mock_redis.ping.side_effect = ConnectionError("redis down")

    with patch("web.app.main.ping_db", return_value=True), \
         patch("web.app.main.get_redis_client", return_value=mock_redis):
        resp = client.get("/ready")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["dependencies"]["postgres"] == "ok"
    assert body["dependencies"]["redis"] == "unavailable"
    assert set(body["circuit_breakers"].keys()) == {"gemini", "postgres", "redis"}


def test_ready_returns_503_when_postgres_unavailable(client):
    mock_redis = MagicMock()
    mock_redis.ping.return_value = True

    with patch("web.app.main.ping_db", side_effect=RuntimeError("db down")), \
         patch("web.app.main.get_redis_client", return_value=mock_redis):
        resp = client.get("/ready")

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "not_ready"
    assert body["dependencies"]["postgres"] == "unavailable"


def test_settings_accepts_database_url_alias(monkeypatch):
    monkeypatch.delenv("WEB_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@localhost:5432/db")
    monkeypatch.setenv("APP_USERNAME", "admin")
    monkeypatch.setenv("APP_PASSWORD", "secret")
    monkeypatch.setenv("SECRET_KEY", "k")

    cfg = Settings(_env_file=None)
    assert cfg.WEB_DATABASE_URL == "postgresql://u:p@localhost:5432/db"
