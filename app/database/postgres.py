"""
Postgres connection handling with thread-safe connection pooling and an
independent CircuitBreaker.

Owns a single, shared CircuitBreaker instance for Postgres calls -
separate from the Gemini breaker in app/llm/gemini.py and the Redis
breaker in app/cache/redis_client.py. Thresholds and pool sizing are
read from EngineConfig.
"""
import os
import threading

from psycopg2 import extensions as pg_extensions
from psycopg2.pool import ThreadedConnectionPool
from dotenv import load_dotenv

from app.config.engine_config import get_engine_config
from app.reliability.circuit_breaker import CircuitBreaker

load_dotenv()

_postgres_breaker: CircuitBreaker | None = None
_pool: ThreadedConnectionPool | None = None
_pool_lock = threading.Lock()


class _PooledConnection:
    """Thin proxy around a pooled psycopg2 connection so existing callers
    can continue calling `conn.close()` to return connections cleanly
    to the pool instead of closing underlying TCP sockets."""

    def __init__(self, conn, pool: ThreadedConnectionPool):
        self._conn = conn
        self._pool = pool
        self._released = False

    def cursor(self, *args, **kwargs):
        return self._conn.cursor(*args, **kwargs)

    def commit(self):
        return self._conn.commit()

    def rollback(self):
        return self._conn.rollback()

    def __enter__(self):
        self._conn.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self._conn.__exit__(exc_type, exc_val, exc_tb)

    def close(self):
        if self._released:
            return
        self._released = True
        try:
            if not self._conn.closed and self._conn.status != pg_extensions.STATUS_READY:
                self._conn.rollback()
        except Exception:
            pass
        try:
            self._pool.putconn(self._conn, close=bool(self._conn.closed))
        except Exception:
            try:
                self._conn.close()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _get_breaker() -> CircuitBreaker:
    global _postgres_breaker
    if _postgres_breaker is None:
        config = get_engine_config()
        _postgres_breaker = CircuitBreaker(
            failure_threshold=config.postgres_breaker_failure_threshold,
            recovery_timeout_seconds=config.postgres_breaker_recovery_timeout_seconds,
        )
    return _postgres_breaker


def _get_pool() -> ThreadedConnectionPool:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                config = get_engine_config()
                _pool = ThreadedConnectionPool(
                    minconn=config.postgres_pool_min,
                    maxconn=config.postgres_pool_max,
                    host=os.environ.get("POSTGRES_HOST", "localhost"),
                    port=os.environ.get("POSTGRES_PORT", "5432"),
                    dbname=os.environ.get("POSTGRES_DB", "intent_rag"),
                    user=os.environ.get("POSTGRES_USER", "postgres"),
                    password=os.environ.get("POSTGRES_PASSWORD", ""),
                    connect_timeout=config.postgres_connect_timeout_seconds,
                )
    return _pool


def get_connection():
    """Returns a pooled psycopg2 connection wrapped so `.close()` returns
    it to the pool. NOT wrapped in the circuit breaker itself - the
    breaker wraps the actual query execution (see with_db_breaker)."""
    pool = _get_pool()
    conn = pool.getconn()
    if conn.closed:
        pool.putconn(conn, close=True)
        conn = pool.getconn()
    return _PooledConnection(conn, pool)


def close_pool() -> None:
    """Closes all pooled Postgres connections (for clean shutdown/tests)."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.closeall()
            _pool = None


def ping_db() -> bool:
    """Lightweight connectivity check for readiness probes."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        return True
    finally:
        conn.close()


def with_db_breaker(fn, *args, **kwargs):
    """Runs fn(*args, **kwargs) through the shared Postgres circuit
    breaker. Use this to wrap any function that does real DB work."""
    return _get_breaker().call(fn, *args, **kwargs)


def get_db_breaker_state() -> str:
    return _get_breaker().state.value


def reset_db_breaker():
    """Testing/ops escape hatch. Resets the cached breaker instance
    itself, not just its state."""
    global _postgres_breaker
    _postgres_breaker = None
