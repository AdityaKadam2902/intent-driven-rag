"""
Thread-safe Circuit Breaker for external dependencies (Gemini, Postgres, Redis).

CRITICAL DESIGN CONSTRAINT: this breaker's state lives entirely
in-process (plain Python instance attributes), never in Redis or any
shared cache. If the breaker's state lived in the same store as the
cache, a cache outage would break the safety mechanism protecting
against API outages.

Three states:
  CLOSED     - normal operation, calls go through
  OPEN       - failures crossed the threshold, calls fail fast without
               attempting the dependency, until the cooldown expires
  HALF_OPEN  - cooldown expired, ONE probe call at a time is allowed
               through; success closes the breaker, failure re-opens it
"""
import threading
import time
from dataclasses import dataclass, field
from enum import Enum


class BreakerState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(Exception):
    """Raised when a call is attempted while the breaker is OPEN (or a
    HALF_OPEN probe is already in flight) - callers should catch this
    and return a graceful fallback, never let it surface raw."""
    pass


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    recovery_timeout_seconds: float = 30.0

    _state: BreakerState = field(default=BreakerState.CLOSED, init=False)
    _consecutive_failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)
    _half_open_probe_in_flight: bool = field(default=False, init=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    @property
    def state(self) -> BreakerState:
        with self._lock:
            if self._state == BreakerState.OPEN and self._opened_at is not None:
                if time.monotonic() - self._opened_at >= self.recovery_timeout_seconds:
                    self._state = BreakerState.HALF_OPEN
            return self._state

    def call(self, fn, *args, **kwargs):
        """Runs fn(*args, **kwargs) through the breaker. Raises
        CircuitOpenError immediately if OPEN or if a HALF_OPEN probe is
        already executing concurrently."""
        probe_acquired = False
        with self._lock:
            current_state = self.state
            if current_state == BreakerState.OPEN:
                raise CircuitOpenError(
                    f"Circuit is open - {self._consecutive_failures} consecutive "
                    f"failures, cooling down for "
                    f"{self.recovery_timeout_seconds}s before retrying."
                )
            if current_state == BreakerState.HALF_OPEN:
                if self._half_open_probe_in_flight:
                    raise CircuitOpenError(
                        "Circuit is half-open - a recovery probe is already in flight."
                    )
                self._half_open_probe_in_flight = True
                probe_acquired = True

        try:
            result = fn(*args, **kwargs)
        except Exception:
            with self._lock:
                if probe_acquired:
                    self._half_open_probe_in_flight = False
                self._record_failure()
            raise
        except BaseException:
            if probe_acquired:
                with self._lock:
                    self._half_open_probe_in_flight = False
            raise
        else:
            with self._lock:
                if probe_acquired:
                    self._half_open_probe_in_flight = False
                self._record_success()
            return result

    def _record_failure(self):
        self._consecutive_failures += 1
        if self._state == BreakerState.HALF_OPEN or self._consecutive_failures >= self.failure_threshold:
            self._state = BreakerState.OPEN
            self._opened_at = time.monotonic()

    def _record_success(self):
        self._consecutive_failures = 0
        self._state = BreakerState.CLOSED
        self._opened_at = None

    def reset(self):
        """Manually force back to CLOSED - mainly for tests or ops recovery."""
        with self._lock:
            self._state = BreakerState.CLOSED
            self._consecutive_failures = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False
