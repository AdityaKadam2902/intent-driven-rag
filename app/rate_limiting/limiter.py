"""
Rate limiting and bounded transient-retry utilities.

Retries ONLY transient errors (429 rate-limit, 502/503/504 service errors,
timeouts, connection resets) with exponential backoff + jitter BEFORE
tripping the circuit breaker. Never retries CircuitOpenError or permanent
client/auth errors (400, 401, 403, ValueError).
"""
import random
import threading
import time

from app.reliability.circuit_breaker import CircuitOpenError

_TRANSIENT_MARKERS = (
    "429",
    "502",
    "503",
    "504",
    "rate limit",
    "resource exhausted",
    "quota",
    "temporarily unavailable",
    "timed out",
    "timeout",
    "connection reset",
)


def is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, CircuitOpenError):
        return False
    if isinstance(exc, (ValueError, TypeError, KeyError, PermissionError)):
        return False
    if isinstance(exc, (TimeoutError, ConnectionResetError)):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


def retry_with_backoff(
    fn,
    *args,
    max_retries: int = 2,
    base_delay_seconds: float = 0.5,
    max_delay_seconds: float = 4.0,
    **kwargs,
):
    """Executes `fn(*args, **kwargs)`, retrying transient errors up to
    `max_retries` times with exponential backoff and full jitter."""
    attempt = 0
    while True:
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt >= max_retries or not is_transient_error(exc):
                raise
            cap = min(max_delay_seconds, base_delay_seconds * (2 ** attempt))
            delay = random.uniform(cap * 0.5, cap)
            attempt += 1
            time.sleep(delay)


class TokenBucketLimiter:
    """Thread-safe token bucket rate limiter for outbound API calls."""

    def __init__(self, rate_per_second: float, capacity: float):
        self._rate = max(0.1, rate_per_second)
        self._capacity = max(1.0, capacity)
        self._tokens = self._capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> float:
        """Blocks until `tokens` are available and returns wait duration."""
        waited = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_refill
                self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
                self._last_refill = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                deficit = tokens - self._tokens
                sleep_for = deficit / self._rate
            time.sleep(sleep_for)
            waited += sleep_for
