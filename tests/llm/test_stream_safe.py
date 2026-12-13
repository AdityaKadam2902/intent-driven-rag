import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pytest

from app.llm.gemini import generate_content_stream_safe, get_breaker_state, reset_breaker
from app.reliability.circuit_breaker import CircuitOpenError


def setup_function():
    reset_breaker()


def _chunk(text):
    c = MagicMock()
    c.text = text
    return c


def _client(stream_factory):
    client = MagicMock()
    client.models.generate_content_stream.side_effect = stream_factory
    return client


def test_yields_every_chunk_including_the_first():
    client = _client(lambda **kw: iter([_chunk("Hel"), _chunk("lo"), _chunk("!")]))
    with patch("app.llm.gemini.get_client", return_value=client):
        texts = [c.text for c in generate_content_stream_safe(model="m", contents="p")]
    assert texts == ["Hel", "lo", "!"]


def test_empty_stream_returns_an_empty_iterator_not_an_error():
    client = _client(lambda **kw: iter([]))
    with patch("app.llm.gemini.get_client", return_value=client):
        assert list(generate_content_stream_safe(model="m", contents="p")) == []
    assert get_breaker_state() == "closed"


def test_failure_opening_the_stream_counts_against_the_breaker_and_opens_it():
    def boom(**kw):
        raise RuntimeError("429 rate limited")
    client = _client(boom)
    with patch("app.llm.gemini.get_client", return_value=client):
        for _ in range(3):
            with pytest.raises(RuntimeError):
                generate_content_stream_safe(model="m", contents="p")
        assert get_breaker_state() == "open"
        with pytest.raises(CircuitOpenError):
            generate_content_stream_safe(model="m", contents="p")
    assert client.models.generate_content_stream.call_count == 3   # 4th never attempted


def test_arguments_are_passed_through_to_the_client():
    client = _client(lambda **kw: iter([_chunk("x")]))
    with patch("app.llm.gemini.get_client", return_value=client):
        list(generate_content_stream_safe(model="gemini-x", contents="hello"))
    client.models.generate_content_stream.assert_called_once_with(model="gemini-x", contents="hello")
