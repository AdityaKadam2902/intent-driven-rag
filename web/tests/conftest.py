import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

os.environ["APP_USERNAME"] = "testuser"
os.environ["APP_PASSWORD"] = "testpass"
os.environ["SECRET_KEY"] = "test-secret-key-not-for-prod"
os.environ.setdefault("DATABASE_URL", "postgresql://postgres@localhost/intent_rag")
os.environ["CSRF_ENABLED"] = "false"
os.environ["SESSION_REVALIDATE"] = "false"
os.environ["AUDIT_ADMIN_ACTIONS"] = "false"

from web.app.config import get_settings
from web.app.main import app

get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _reset_auth_state():
    from app.observability.metrics import reset_metrics
    from web.app.auth.rate_limit import reset_all
    from web.app.dependencies import reset_user_cache

    reset_all()
    reset_user_cache()
    reset_metrics()
    yield
    reset_all()
    reset_user_cache()
    reset_metrics()


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def logged_in_client():
    c = TestClient(app)
    c.post("/login", data={"username": "testuser", "password": "testpass"})
    return c


@pytest.fixture
def client_with_role():
    """Factory returning a TestClient authenticated as a specific role."""
    def _make(role: str) -> TestClient:
        c = TestClient(app)
        with patch(
            "web.app.auth.routes.authenticate_user",
            return_value={"id": 1, "username": "u1", "role": role},
        ), patch("web.app.auth.routes.get_connection") as mock_conn:
            mock_conn.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = {"id": 1}
            c.post("/login", data={"username": "u1", "password": "pw"})
        return c

    return _make
