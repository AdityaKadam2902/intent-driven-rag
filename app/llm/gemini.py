"""
Thin wrapper around the Gemini client with transient retry and a shared
CircuitBreaker.
"""
import itertools
import os

from dotenv import load_dotenv
from google import genai

from app.config.engine_config import get_engine_config
from app.observability.metrics import record_llm_call
from app.rate_limiting.limiter import retry_with_backoff
from app.reliability.circuit_breaker import CircuitBreaker

load_dotenv()

_client: genai.Client | None = None

DEFAULT_MODEL = "gemini-3.1-flash-lite"

_gemini_breaker: CircuitBreaker | None = None


def _get_breaker() -> CircuitBreaker:
    global _gemini_breaker
    if _gemini_breaker is None:
        config = get_engine_config()
        _gemini_breaker = CircuitBreaker(
            failure_threshold=config.gemini_breaker_failure_threshold,
            recovery_timeout_seconds=config.gemini_breaker_recovery_timeout_seconds,
        )
    return _gemini_breaker


def get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not found in environment. "
                "Create a .env file in the project root with: "
                "GEMINI_API_KEY=your_key_here"
            )
        _client = genai.Client(api_key=api_key)
    return _client


def with_gemini_breaker(fn, *args, **kwargs):
    """Runs any Gemini SDK call through transient retry + shared breaker."""
    config = get_engine_config()
    return _get_breaker().call(
        retry_with_backoff,
        fn,
        *args,
        max_retries=config.llm_max_retries,
        base_delay_seconds=config.llm_retry_base_delay_seconds,
        **kwargs,
    )


def generate_content_safe(**kwargs):
    """Wraps generation through transient retry + shared circuit breaker."""
    config = get_engine_config()
    client = get_client()
    record_llm_call("gemini", "generate")
    return _get_breaker().call(
        retry_with_backoff,
        client.models.generate_content,
        max_retries=config.llm_max_retries,
        base_delay_seconds=config.llm_retry_base_delay_seconds,
        **kwargs,
    )


def generate_content_stream_safe(**kwargs):
    """Streaming counterpart of generate_content_safe."""
    client = get_client()
    record_llm_call("gemini", "stream")

    def _open():
        iterator = iter(client.models.generate_content_stream(**kwargs))
        first = next(iterator, None)
        if first is None:
            return iter(())
        return itertools.chain([first], iterator)

    return _get_breaker().call(_open)


def get_breaker_state() -> str:
    return _get_breaker().state.value


def reset_breaker():
    """Testing/ops escape hatch."""
    global _gemini_breaker
    _gemini_breaker = None
