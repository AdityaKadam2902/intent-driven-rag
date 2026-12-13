import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.observability.metrics import (
    MetricsRegistry,
    dec_in_flight,
    inc_in_flight,
    metrics_snapshot,
    record_http_request,
    record_llm_call,
    record_pipeline_node,
    render_prometheus,
    reset_metrics,
)


def setup_function():
    reset_metrics()


def test_counters_gauges_and_histograms_render_prometheus_format():
    record_http_request("GET", "/health", 200, 12.0)
    record_llm_call("gemini", "generate")
    inc_in_flight()
    inc_in_flight()
    dec_in_flight()
    record_pipeline_node("retrieve", 42.0)

    text = render_prometheus()

    assert (
        'veripolicy_http_requests_total{method="GET",path="/health",status="200"} 1'
        in text
    )
    assert 'veripolicy_llm_calls_total{kind="generate",provider="gemini"} 1' in text
    assert "veripolicy_http_requests_in_flight 1" in text
    assert "# TYPE veripolicy_pipeline_node_duration_ms histogram" in text
    assert 'veripolicy_pipeline_node_duration_ms_count{node="retrieve"} 1' in text
    assert 'le="+Inf"' in text


def test_histogram_buckets_are_cumulative():
    registry = MetricsRegistry()
    registry.observe("latency_ms", 12.0)
    registry.observe("latency_ms", 80.0)

    rendered = registry.render()

    assert 'latency_ms_bucket{le="25"} 1' in rendered
    assert 'latency_ms_bucket{le="100"} 2' in rendered
    assert "latency_ms_count 2" in rendered


def test_reset_clears_all_metric_types():
    record_http_request("POST", "/x", 500, 3.0)
    record_pipeline_node("retrieve", 1.0)

    reset_metrics()
    snapshot = metrics_snapshot()

    assert snapshot["counters"] == []
    assert snapshot["gauges"] == []
    assert snapshot["histograms"] == []
    assert "veripolicy_http_requests_total" not in render_prometheus()


def test_generate_content_safe_records_llm_call(monkeypatch):
    from app.llm import gemini

    class FakeModels:
        def generate_content(self, **kwargs):
            return type("R", (), {"text": "ok"})()

    class FakeClient:
        models = FakeModels()

    monkeypatch.setattr(gemini, "get_client", lambda: FakeClient())
    gemini.reset_breaker()

    gemini.generate_content_safe(model="m", contents="hi", config=None)

    text = render_prometheus()
    assert 'veripolicy_llm_calls_total{kind="generate",provider="gemini"} 1' in text
