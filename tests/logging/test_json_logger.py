"""
Tests for Phase 6 structured JSON logger and trace_id propagation.
"""
import json
import logging

from app.logging.logger import JsonLogFormatter, get_trace_id, set_trace_id


def test_json_formatter_includes_trace_id_and_extras():
    formatter = JsonLogFormatter()
    set_trace_id("trace-abc-123")
    try:
        assert get_trace_id() == "trace-abc-123"
        record = logging.LogRecord(
            name="veripolicy.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="Cache lookup completed",
            args=(),
            exc_info=None,
        )
        record.latency_ms = 2.4
        record.user_role = "manager"

        line = formatter.format(record)
        payload = json.loads(line)
        assert payload["level"] == "INFO"
        assert payload["logger"] == "veripolicy.test"
        assert payload["message"] == "Cache lookup completed"
        assert payload["trace_id"] == "trace-abc-123"
        assert payload["latency_ms"] == 2.4
        assert payload["user_role"] == "manager"
        assert "timestamp" in payload
    finally:
        set_trace_id(None)
