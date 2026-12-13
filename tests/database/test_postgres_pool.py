from unittest.mock import MagicMock, patch

from app.database import postgres


def test_pooled_connection_returns_to_pool_on_close():
    postgres.close_pool()
    fake_raw = MagicMock()
    fake_raw.closed = False
    fake_raw.status = postgres.pg_extensions.STATUS_READY

    fake_pool = MagicMock()
    fake_pool.getconn.return_value = fake_raw

    with patch("app.database.postgres.ThreadedConnectionPool", return_value=fake_pool):
        conn = postgres.get_connection()
        with conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        conn.close()
        conn.close()  # idempotent second close must not double-release

    fake_pool.putconn.assert_called_once_with(fake_raw, close=False)
    postgres.close_pool()
