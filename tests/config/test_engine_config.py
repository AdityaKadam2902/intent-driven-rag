"""
Proves the engine config actually controls the breakers, not just that
both exist independently. Tests both: (1) defaults match what was
previously hardcoded, so introducing the config layer changed nothing
about runtime behavior, and (2) env var overrides genuinely take effect.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.config.engine_config import get_engine_config


def setup_function():
    get_engine_config.cache_clear()
    import app.llm.gemini as gemini_module
    import app.database.postgres as postgres_module
    gemini_module._gemini_breaker = None
    postgres_module._postgres_breaker = None
    for key in [
        "ENGINE_GEMINI_BREAKER_FAILURE_THRESHOLD",
        "ENGINE_GEMINI_BREAKER_RECOVERY_TIMEOUT_SECONDS",
        "ENGINE_POSTGRES_BREAKER_FAILURE_THRESHOLD",
        "ENGINE_RETRIEVE_TOP_N",
        "ENGINE_RERANK_TOP_N",
    ]:
        os.environ.pop(key, None)


def teardown_function():
    setup_function()


def test_defaults_match_previously_hardcoded_values():
    """Introducing the config layer must not silently change behavior -
    every default here must match what was hardcoded before this
    config existed."""
    config = get_engine_config()

    assert config.retrieve_top_n == 20
    assert config.rerank_top_n == 5
    assert config.high_confidence_threshold == 0.6
    assert config.medium_confidence_threshold == 0.4
    assert config.gemini_breaker_failure_threshold == 3
    assert config.gemini_breaker_recovery_timeout_seconds == 30.0
    assert config.postgres_breaker_failure_threshold == 5
    assert config.postgres_breaker_recovery_timeout_seconds == 20.0


def test_vector_and_text_weights_sum_to_one():
    config = get_engine_config()
    config.validate_weights()


def test_gemini_breaker_uses_config_threshold():
    """The actual integration proof: does app/llm/gemini.py's breaker
    genuinely read from config, not just have a config object sitting
    unused nearby?"""
    os.environ["ENGINE_GEMINI_BREAKER_FAILURE_THRESHOLD"] = "1"
    get_engine_config.cache_clear()

    import app.llm.gemini as gemini_module
    gemini_module._gemini_breaker = None

    breaker = gemini_module._get_breaker()

    assert breaker.failure_threshold == 1


def test_postgres_breaker_uses_config_threshold():
    os.environ["ENGINE_POSTGRES_BREAKER_FAILURE_THRESHOLD"] = "2"
    get_engine_config.cache_clear()

    import app.database.postgres as postgres_module
    postgres_module._postgres_breaker = None

    breaker = postgres_module._get_breaker()

    assert breaker.failure_threshold == 2


def test_gemini_and_postgres_breakers_can_have_different_thresholds_via_config():
    """Confirms the two breakers stay independently configurable, not
    accidentally merged into one shared setting."""
    os.environ["ENGINE_GEMINI_BREAKER_FAILURE_THRESHOLD"] = "7"
    os.environ["ENGINE_POSTGRES_BREAKER_FAILURE_THRESHOLD"] = "9"
    get_engine_config.cache_clear()

    import app.llm.gemini as gemini_module
    import app.database.postgres as postgres_module
    gemini_module._gemini_breaker = None
    postgres_module._postgres_breaker = None

    gemini_breaker = gemini_module._get_breaker()
    postgres_breaker = postgres_module._get_breaker()

    assert gemini_breaker.failure_threshold == 7
    assert postgres_breaker.failure_threshold == 9


# ---------------------------------------------------------------------
# Every setting must actually drive behaviour (not just exist).
# ---------------------------------------------------------------------
import pytest
from unittest.mock import MagicMock, patch


@pytest.fixture
def env(monkeypatch):
    """Set ENGINE_* variables for one test and rebuild the cached config
    before AND after, so tests can't leak settings into each other."""
    def _set(**values):
        for key, value in values.items():
            monkeypatch.setenv(f"ENGINE_{key.upper()}", str(value))
        get_engine_config.cache_clear()
    yield _set
    get_engine_config.cache_clear()


def _chunk(score):
    from app.retrieval.retrievers.hybrid_retriever import RetrievedChunk
    return RetrievedChunk("1", "1", "Doc", "1.0", "H", "c", None, None, [], [], [], score, score, score)


def test_rerank_top_n_changes_how_many_chunks_survive(env):
    from app.graph.nodes.retrieval.rerank import rerank
    env(rerank_top_n=2)
    assert len(rerank({"retrieved_chunks": [_chunk(0.5)] * 10})["retrieved_chunks"]) == 2


def test_retrieve_top_n_changes_the_search_limit(env):
    from app.graph.nodes.retrieval.retrieve import retrieve
    env(retrieve_top_n=7)
    with patch("app.graph.nodes.retrieval.retrieve.hybrid_search", return_value=[]) as search, \
         patch("app.graph.nodes.retrieval.retrieve.search_facts", return_value=[]):
        retrieve({"user_message": "q"})
    assert search.call_args.kwargs["limit"] == 7


def test_confidence_thresholds_change_the_label(env):
    from app.graph.nodes.generation.synthesize import _compute_confidence
    chunks = [_chunk(0.7)]
    assert _compute_confidence(chunks) == "High"          # default high threshold is 0.6
    env(high_confidence_threshold=0.9, medium_confidence_threshold=0.8)
    assert _compute_confidence(chunks) == "Low"           # 0.7 is now below both


def test_hybrid_weights_come_from_config_unless_overridden(env):
    from app.retrieval.retrievers import hybrid_retriever as hr
    env(vector_weight=0.5, text_weight=0.5)
    with patch.object(hr, "with_db_breaker", return_value=[]) as run, patch.object(hr, "embed_query", return_value=[0.1]):
        hr.hybrid_search("q")
        assert run.call_args.args[3:5] == (0.5, 0.5)          # weights handed to the SQL query
        hr.hybrid_search("q", vector_weight=0.9, text_weight=0.1)
        assert run.call_args.args[3:5] == (0.9, 0.1)          # explicit arguments still win


def test_ingestion_pacing_comes_from_config(env):
    from app.ingestion.embeddings import embedder
    from app.ingestion.processors.chunker import Chunk
    env(ingestion_call_pacing_seconds=1.5, embedding_batch_size=1)
    resp = MagicMock()
    resp.embeddings = [MagicMock(values=[0.1])]
    client = MagicMock()
    client.models.embed_content.return_value = resp
    chunks = [Chunk(heading_path="A", content="a", chunk_index=0), Chunk(heading_path="B", content="b", chunk_index=1)]
    with patch.object(embedder, "get_client", return_value=client), patch.object(embedder.time, "sleep") as sleep:
        embedder.embed_chunks(chunks)
    sleep.assert_called_once_with(1.5)


def test_redis_breaker_thresholds_come_from_config(env):
    import app.cache.redis_client as rc
    env(redis_breaker_failure_threshold=9, redis_breaker_recovery_timeout_seconds=4.0)
    rc.reset_redis_breaker()
    breaker = rc._get_breaker()
    assert (breaker.failure_threshold, breaker.recovery_timeout_seconds) == (9, 4.0)
    rc.reset_redis_breaker()


def test_invalid_weights_rejected_automatically():
    from pydantic import ValidationError
    from app.config.engine_config import EngineConfig

    with pytest.raises(ValidationError):
        EngineConfig(vector_weight=0.8, text_weight=0.8, _env_file=None)
