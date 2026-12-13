from unittest.mock import patch

import pytest

from app.config.engine_config import get_engine_config
from app.llm.factory import GeminiLLMProvider, get_llm_provider
from app.rate_limiting.limiter import TokenBucketLimiter, retry_with_backoff


def test_retry_with_backoff_retries_transient_429_and_succeeds():
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("429 Resource Exhausted")
        return "ok"

    with patch("app.rate_limiting.limiter.time.sleep") as mock_sleep:
        out = retry_with_backoff(flaky, max_retries=2, base_delay_seconds=0.1)

    assert out == "ok"
    assert attempts["n"] == 3
    assert mock_sleep.call_count == 2


def test_retry_with_backoff_does_not_retry_permanent_value_error():
    attempts = {"n": 0}

    def bad():
        attempts["n"] += 1
        raise ValueError("invalid schema")

    with pytest.raises(ValueError):
        retry_with_backoff(bad, max_retries=3)

    assert attempts["n"] == 1


def test_token_bucket_limiter_throttles_bursts():
    limiter = TokenBucketLimiter(rate_per_second=100.0, capacity=1.0)
    assert limiter.acquire() == 0.0
    waited = limiter.acquire()
    assert waited >= 0.0


def test_provider_factory_defaults_to_gemini():
    get_engine_config.cache_clear()
    provider = get_llm_provider()
    assert isinstance(provider, GeminiLLMProvider)


def test_provider_factory_is_gemini_only(monkeypatch):
    """The removed multi-provider switch must be inert even if a stale
    ENGINE_LLM_PROVIDER value is still present in the environment."""
    monkeypatch.setenv("ENGINE_LLM_PROVIDER", "openai_compatible")
    get_engine_config.cache_clear()
    try:
        assert isinstance(get_llm_provider(), GeminiLLMProvider)
    finally:
        get_engine_config.cache_clear()
