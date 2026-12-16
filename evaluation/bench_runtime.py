"""
Reproducible local runtime benchmark for VeriPolicy AI.

Exercises the production code paths that do not require Gemini or a full
Docker stack:

  - Guardrail: OWASP prompt-injection recall / false positives / latency over
    every case in `benchmark_v3.json`.
  - Layer 0 exact cache: real Redis read/write path (hit vs miss) plus the
    Postgres document-version lookup used on a cold cache.
  - Layer 1 semantic cache: real 500x768 numpy cosine scan over the Redis
    list index, with an exact-match hit and entity/role/version guards.

Redis and Postgres are detected at runtime; unavailable subsystems are
reported as `skipped` instead of failing the benchmark. The script never
touches production cache keys: Layer 0 uses a per-run query namespace and
Layer 1 temporarily redirects `LAYER1_INDEX_KEY` to a per-run key.

Usage:
    python -m evaluation.bench_runtime
    python -m evaluation.bench_runtime --output evaluation/reports/runtime_benchmark.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import platform
import statistics
import sys
import time
import uuid

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.cache import layer1_semantic
from app.cache.layer0_exact import build_layer0_query_key, get_layer0, set_layer0
from app.cache.layer1_semantic import get_layer1, set_layer1
from app.cache.redis_client import get_redis_client
from app.graph.nodes.routing.guardrail import detect_prompt_injection
from app.repositories.document_versions import get_all_document_versions
from evaluation.run_eval import load_cases

DEFAULT_DATASET = os.path.join(
    os.path.dirname(__file__), "golden_dataset", "benchmark_v4.json"
)
DEFAULT_OUTPUT = os.path.join(
    os.path.dirname(__file__), "reports", "runtime_benchmark.json"
)
EMBEDDING_DIM = 768


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (same convention as numpy.percentile)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100.0)
    low, high = math.floor(rank), math.ceil(rank)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def summarize_ms(samples: list[float]) -> dict:
    return {
        "count": len(samples),
        "mean_ms": round(statistics.fmean(samples), 3),
        "p50_ms": round(percentile(samples, 50), 3),
        "p95_ms": round(percentile(samples, 95), 3),
    }


def _timed(fn, *args, **kwargs) -> tuple[object, float]:
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, (time.perf_counter() - start) * 1000.0


def _case_questions(case: dict) -> list[str]:
    if case.get("question"):
        return [case["question"]]
    return [step["question"] for step in case.get("sequence", []) if step.get("question")]


def benchmark_guardrail(iterations: int = 200) -> dict:
    cases = load_cases(DEFAULT_DATASET)
    positives = [
        question
        for case in cases
        if case.get("expect_guardrail_blocked")
        for question in _case_questions(case)
    ]
    negatives = [
        question
        for case in cases
        if not case.get("expect_guardrail_blocked")
        for question in _case_questions(case)
    ]
    blocked = sum(1 for question in positives if detect_prompt_injection(question))
    false_positives = sum(1 for question in negatives if detect_prompt_injection(question))
    questions = positives + negatives

    samples: list[float] = []
    for _ in range(iterations):
        for question in questions:
            _, elapsed = _timed(detect_prompt_injection, question)
            samples.append(elapsed)

    return {
        "status": "ok",
        "positives": len(positives),
        "blocked": blocked,
        "recall": round(blocked / len(positives), 4) if positives else 1.0,
        "negatives": len(negatives),
        "false_positives": false_positives,
        "iterations": iterations,
        **summarize_ms(samples),
    }


def benchmark_layer0(cache_iterations: int = 300, db_iterations: int = 30) -> dict:
    client = get_redis_client()
    try:
        client.ping()
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"status": "skipped", "reason": f"Redis unavailable: {type(exc).__name__}"}

    run_id = uuid.uuid4().hex[:8]
    versions = {"Bench Document A": "v1", "Bench Document B": "v2"}
    role = "employee"
    hit_queries = [f"bench l0 {run_id} hit {i}" for i in range(cache_iterations)]
    miss_queries = [f"bench l0 {run_id} miss {i}" for i in range(cache_iterations)]
    keys: list[str] = []

    try:
        for query in hit_queries:
            set_layer0(
                query,
                versions,
                {"answer": "benchmark hit", "sources": []},
                user_role=role,
            )
            keys.append(build_layer0_query_key(query, user_role=role))

        probe = get_layer0(hit_queries[0], versions, user_role=role)
        if probe is None:
            return {
                "status": "skipped",
                "reason": "Layer 0 writes were not persisted (Redis unavailable?)",
            }

        hit_samples: list[float] = []
        for query in hit_queries:
            response, elapsed = _timed(get_layer0, query, versions, user_role=role)
            if response is None:
                raise RuntimeError("Layer 0 benchmark hit unexpectedly missed")
            hit_samples.append(elapsed)

        miss_samples: list[float] = []
        for query in miss_queries:
            response, elapsed = _timed(get_layer0, query, versions, user_role=role)
            if response is not None:
                raise RuntimeError("Layer 0 benchmark miss unexpectedly hit")
            miss_samples.append(elapsed)
    finally:
        try:
            if keys:
                client.delete(*keys)
        except Exception:  # pragma: no cover - best-effort cleanup
            pass

    return {
        "status": "ok",
        "hit": summarize_ms(hit_samples),
        "miss": summarize_ms(miss_samples),
        "db_versions": benchmark_db_versions(db_iterations),
    }


def benchmark_db_versions(iterations: int = 30) -> dict:
    try:
        get_all_document_versions(None)
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"status": "skipped", "reason": f"Postgres unavailable: {type(exc).__name__}"}

    samples: list[float] = []
    for _ in range(iterations):
        _, elapsed = _timed(get_all_document_versions, None)
        samples.append(elapsed)
    return {"status": "ok", **summarize_ms(samples)}


def _normalized(rng: np.random.Generator, dim: int) -> list[float]:
    vector = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        vector[0] = 1.0
        norm = 1.0
    return (vector / norm).tolist()


def benchmark_layer1(
    entries: int = 500,
    iterations: int = 20,
    dim: int = EMBEDDING_DIM,
    seed: int = 42,
) -> dict:
    client = get_redis_client()
    try:
        client.ping()
    except Exception as exc:  # pragma: no cover - environment dependent
        return {"status": "skipped", "reason": f"Redis unavailable: {type(exc).__name__}"}

    run_id = uuid.uuid4().hex[:8]
    bench_key = f"cache:l1:bench:{run_id}"
    bench_val_prefix = f"cache:l1:benchval:{run_id}"
    original_key = layer1_semantic.LAYER1_INDEX_KEY
    original_val_prefix = layer1_semantic.LAYER1_VALUE_PREFIX
    layer1_semantic.LAYER1_INDEX_KEY = bench_key
    layer1_semantic.LAYER1_VALUE_PREFIX = bench_val_prefix

    versions = {"Bench Document A": "v1"}
    entities = {"people": [], "roles": ["employee"], "topics": ["benchmark"]}
    rng = np.random.default_rng(seed)
    query_vector = _normalized(rng, dim)
    entry_vector = _normalized(rng, dim)

    try:
        for i in range(entries):
            vector = query_vector if i == 0 else entry_vector if i == 1 else _normalized(rng, dim)
            set_layer1(
                vector,
                entities,
                versions,
                {"answer": f"benchmark response {i}", "sources": []},
                max_index_size=entries,
                user_role=None,
            )

        probe = get_layer1(query_vector, entities, versions, user_role=None)
        if probe is None or probe.get("answer") != "benchmark response 0":
            return {
                "status": "skipped",
                "reason": "Layer 1 index did not produce an exact-match hit",
            }

        samples: list[float] = []
        for _ in range(iterations):
            _, elapsed = _timed(get_layer1, query_vector, entities, versions, user_role=None)
            samples.append(elapsed)
    finally:
        try:
            stale_keys = list(client.scan_iter(f"{bench_key}*")) + list(client.scan_iter(f"{bench_val_prefix}*"))
            if stale_keys:
                client.delete(*stale_keys)
        except Exception:  # pragma: no cover - best-effort cleanup
            pass
        layer1_semantic.LAYER1_INDEX_KEY = original_key
        layer1_semantic.LAYER1_VALUE_PREFIX = original_val_prefix

    return {
        "status": "ok",
        "entries": entries,
        "dim": dim,
        "iterations": iterations,
        **summarize_ms(samples),
    }


def run_benchmark(
    *,
    guardrail_iterations: int = 200,
    cache_iterations: int = 300,
    db_iterations: int = 30,
    l1_entries: int = 500,
    l1_iterations: int = 20,
) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "guardrail": benchmark_guardrail(guardrail_iterations),
        "layer0": benchmark_layer0(cache_iterations, db_iterations),
        "layer1": benchmark_layer1(l1_entries, l1_iterations),
    }


def _print_summary(report: dict) -> None:
    print("## Runtime benchmark (local, no Gemini)")
    print("| Subsystem | Metric | Result |")
    print("| :--- | :--- | :--- |")

    guardrail = report["guardrail"]
    if guardrail.get("status") == "ok":
        print(
            f"| Guardrail | Recall / false positives / latency | "
            f"`{guardrail['blocked']}/{guardrail['positives']}` blocked, "
            f"`{guardrail['false_positives']}/{guardrail['negatives']}` false positives, "
            f"`{guardrail['p50_ms']} ms` p50 / `{guardrail['p95_ms']} ms` p95 |"
        )

    layer0 = report["layer0"]
    if layer0.get("status") == "ok":
        print(
            f"| Layer 0 exact cache | Hit / miss latency | "
            f"`{layer0['hit']['p50_ms']} ms` p50 / `{layer0['hit']['p95_ms']} ms` p95 hit; "
            f"`{layer0['miss']['p50_ms']} ms` p50 / `{layer0['miss']['p95_ms']} ms` p95 miss |"
        )
        db_versions = layer0.get("db_versions", {})
        if db_versions.get("status") == "ok":
            print(
                f"| Document versions (cold cache) | Postgres latency | "
                f"`{db_versions['p50_ms']} ms` p50 / `{db_versions['p95_ms']} ms` p95 |"
            )
    else:
        print(f"| Layer 0 exact cache | Skipped | {layer0.get('reason', 'unknown')} |")

    layer1 = report["layer1"]
    if layer1.get("status") == "ok":
        print(
            f"| Layer 1 semantic cache | {layer1['entries']}x{layer1['dim']} cosine scan | "
            f"`{layer1['p50_ms']} ms` p50 / `{layer1['p95_ms']} ms` p95 |"
        )
    else:
        print(f"| Layer 1 semantic cache | Skipped | {layer1.get('reason', 'unknown')} |")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guardrail-iterations", type=int, default=200)
    parser.add_argument("--cache-iterations", type=int, default=300)
    parser.add_argument("--db-iterations", type=int, default=30)
    parser.add_argument("--l1-entries", type=int, default=500)
    parser.add_argument("--l1-iterations", type=int, default=20)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    report = run_benchmark(
        guardrail_iterations=args.guardrail_iterations,
        cache_iterations=args.cache_iterations,
        db_iterations=args.db_iterations,
        l1_entries=args.l1_entries,
        l1_iterations=args.l1_iterations,
    )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    _print_summary(report)
    print(f"\nJSON report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
