from app.observability.metrics import reset_metrics


def test_trace_id_is_echoed_when_provided(client):
    resp = client.get("/health", headers={"X-Trace-ID": "trace-abc"})
    assert resp.status_code == 200
    assert resp.headers["x-trace-id"] == "trace-abc"


def test_trace_id_is_generated_when_absent(client):
    resp = client.get("/health")
    trace_id = resp.headers.get("x-trace-id")
    assert trace_id is not None
    assert len(trace_id) == 32
    int(trace_id, 16)


def test_http_metrics_are_exposed_on_metrics_endpoint(client):
    reset_metrics()
    client.get("/health")

    body = client.get("/metrics").text

    assert "veripolicy_http_requests_total" in body
    assert "veripolicy_http_request_duration_ms" in body
    assert "veripolicy_http_requests_in_flight" in body


def test_http_metrics_record_route_and_status(client):
    reset_metrics()
    client.get("/health")

    body = client.get("/metrics").text

    assert 'path="/health"' in body
    assert 'status="200"' in body
