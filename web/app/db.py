import threading
from contextlib import contextmanager
from queue import Empty, LifoQueue

import psycopg
from psycopg.rows import dict_row

from web.app.config import get_settings

_pool: LifoQueue | None = None
_pool_lock = threading.Lock()


def _create_connection():
    settings = get_settings()
    return psycopg.connect(
        settings.WEB_DATABASE_URL,
        row_factory=dict_row,
        connect_timeout=settings.WEB_DB_CONNECT_TIMEOUT_SECONDS,
    )


def _get_pool() -> LifoQueue:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                _pool = LifoQueue(maxsize=max(1, get_settings().WEB_DB_POOL_MAX))
    return _pool


def _acquire():
    pool = _get_pool()
    try:
        conn = pool.get_nowait()
    except Empty:
        return _create_connection()
    if conn.closed or conn.broken:
        try:
            conn.close()
        except Exception:
            pass
        return _create_connection()
    return conn


def _release(conn) -> None:
    if conn.closed or conn.broken:
        try:
            conn.close()
        except Exception:
            pass
        return
    try:
        _get_pool().put_nowait(conn)
    except Exception:
        try:
            conn.close()
        except Exception:
            pass


@contextmanager
def get_connection():
    conn = _acquire()
    succeeded = False
    try:
        yield conn
        conn.commit()
        succeeded = True
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        if succeeded:
            _release(conn)
        else:
            try:
                conn.close()
            except Exception:
                pass


def close_pool() -> None:
    global _pool
    with _pool_lock:
        if _pool is None:
            return
        while True:
            try:
                conn = _pool.get_nowait()
            except Empty:
                break
            try:
                conn.close()
            except Exception:
                pass
        _pool = None


def reset_pool() -> None:
    close_pool()
