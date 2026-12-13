"""
In-process login throttling to blunt credential brute-force attacks.

Tracks failed attempts per (client IP, username) in a sliding window and
locks the key for a cooldown once the threshold is exceeded. State lives in
process memory, which fits the documented single-worker deployment; a
Redis-backed store can replace it for multi-worker setups without changing
the call sites.
"""
import math
import threading
import time
from collections import deque

from web.app.config import get_settings

_attempts: dict[str, deque[float]] = {}
_locked_until: dict[str, float] = {}
_lock = threading.Lock()
_clock = time.monotonic


def _policy() -> tuple[bool, int, int, int]:
    settings = get_settings()
    return (
        settings.LOGIN_RATE_LIMIT_ENABLED,
        settings.LOGIN_MAX_ATTEMPTS,
        settings.LOGIN_WINDOW_SECONDS,
        settings.LOGIN_LOCKOUT_SECONDS,
    )


def login_key(client_host: str | None, username: str) -> str:
    host = (client_host or "unknown").strip().lower()
    return f"{host}:{(username or '').strip().lower()}"


def is_locked(key: str) -> tuple[bool, int]:
    """Returns (locked, seconds_remaining) for the given attempt key."""
    enabled, _max_attempts, _window, _lockout = _policy()
    if not enabled:
        return False, 0
    now = _clock()
    with _lock:
        until = _locked_until.get(key, 0.0)
        if until > now:
            return True, math.ceil(until - now)
        if until:
            _locked_until.pop(key, None)
            _attempts.pop(key, None)
        return False, 0


def register_failure(key: str) -> None:
    enabled, max_attempts, window, lockout = _policy()
    if not enabled:
        return
    now = _clock()
    with _lock:
        dq = _attempts.setdefault(key, deque())
        dq.append(now)
        cutoff = now - window
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= max_attempts:
            _locked_until[key] = now + lockout


def reset(key: str) -> None:
    with _lock:
        _attempts.pop(key, None)
        _locked_until.pop(key, None)


def reset_all() -> None:
    with _lock:
        _attempts.clear()
        _locked_until.clear()
