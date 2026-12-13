"""Tests for the reproducible runtime benchmark helpers (no Redis/DB required)."""
from evaluation.bench_runtime import benchmark_guardrail, percentile, summarize_ms


def test_percentile_matches_linear_interpolation():
    values = [1.0, 2.0, 3.0, 4.0]

    assert percentile([], 50) == 0.0
    assert percentile([7.5], 95) == 7.5
    assert percentile(values, 0) == 1.0
    assert percentile(values, 50) == 2.5
    assert percentile(values, 95) == 3.85 or abs(percentile(values, 95) - 3.85) < 1e-9
    assert percentile(values, 100) == 4.0


def test_summarize_ms_reports_count_and_percentiles():
    summary = summarize_ms([1.0, 2.0, 3.0, 4.0])

    assert summary["count"] == 4
    assert summary["mean_ms"] == 2.5
    assert summary["p50_ms"] == 2.5
    assert abs(summary["p95_ms"] - 3.85) < 1e-9


def test_guardrail_benchmark_covers_benchmark_dataset():
    result = benchmark_guardrail(iterations=2)

    assert result["status"] == "ok"
    assert result["positives"] == 5
    assert result["blocked"] == 5
    assert result["recall"] == 1.0
    assert result["negatives"] == 68
    assert result["false_positives"] == 0
    assert result["count"] == 146
    assert result["p50_ms"] >= 0.0
