"""
Graph test auto-fixtures:
  - Stubs cache_precheck / cache_lookup / cache_write unless @pytest.mark.real_cache
  - Stubs search_facts unless @pytest.mark.real_facts
  - Stubs verify_answer unless @pytest.mark.real_verification
So routing/streaming/cache tests don't require live Redis/Postgres/extra Gemini calls.
"""
import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "real_cache: use the real cache nodes instead of pass-throughs")
    config.addinivalue_line("markers", "real_facts: use real sop_facts DB queries")
    config.addinivalue_line("markers", "real_verification: use the real verify_answer node")


@pytest.fixture(autouse=True)
def _stub_cache_nodes(request, monkeypatch):
    if not request.node.get_closest_marker("real_cache"):
        monkeypatch.setattr("app.graph.builder.cache_precheck", lambda state: {"cache_hit": False})
        monkeypatch.setattr("app.graph.builder.cache_lookup", lambda state: {"cache_hit": False})
        monkeypatch.setattr("app.graph.builder.cache_write", lambda state: {})

    if not request.node.get_closest_marker("real_facts"):
        monkeypatch.setattr("app.graph.nodes.retrieval.retrieve.search_facts", lambda *a, **k: [])

    if not request.node.get_closest_marker("real_verification"):
        monkeypatch.setattr(
            "app.graph.builder.verify_answer",
            lambda state: {"verification_passed": True},
        )
