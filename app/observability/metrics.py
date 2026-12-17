"""
Lightweight, dependency-free Prometheus metrics registry.

The web process and the query pipeline share this in-process registry; it is
thread-safe because FastAPI runs sync handlers in a thread pool. Counters,
gauges, and fixed-bucket latency histograms are exposed at `GET /metrics`.
"""
from collections import defaultdict
import threading

_BUCKETS = (5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0)

_HELP = {
    "veripolicy_http_requests_total": "HTTP requests by method, route and status",
    "veripolicy_http_request_duration_ms": "HTTP request latency in milliseconds",
    "veripolicy_http_requests_in_flight": "In-flight HTTP requests",
    "veripolicy_pipeline_node_duration_ms": "Query-pipeline node latency in milliseconds",
    "veripolicy_pipeline_duration_ms": "End-to-end query-pipeline latency in milliseconds",
    "veripolicy_llm_calls_total": "Gemini calls by kind (generate/stream/embed)",
    "veripolicy_guardrail_blocks_total": "Prompt-injection, indirect poisoning, and DLP blocks by stage and rule",
    "veripolicy_dlp_redactions_total": "PII and secret DLP redactions by stage and category",
}


def _label_key(labels):
    if not labels:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in labels.items()))


def _escape(value) -> str:
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_labels(key) -> str:
    if not key:
        return ""
    inner = ",".join(f'{k}="{_escape(v)}"' for k, v in key)
    return "{" + inner + "}"


def _fmt_labels_with(key, extra_name: str, extra_value) -> str:
    merged = dict(key)
    merged[extra_name] = extra_value
    return _fmt_labels(tuple(sorted(merged.items())))


def _num(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{value:.6g}"


class MetricsRegistry:
    def __init__(self):
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple], float] = defaultdict(float)
        self._histograms: dict[tuple[str, tuple], dict] = {}

    def inc(self, name: str, labels=None, value: float = 1.0) -> None:
        with self._lock:
            self._counters[(name, _label_key(labels))] += value

    def set_gauge(self, name: str, value: float, labels=None) -> None:
        with self._lock:
            self._gauges[(name, _label_key(labels))] = value

    def add_gauge(self, name: str, value: float, labels=None) -> None:
        with self._lock:
            self._gauges[(name, _label_key(labels))] += value

    def observe(self, name: str, value: float, labels=None) -> None:
        key = (name, _label_key(labels))
        with self._lock:
            hist = self._histograms.get(key)
            if hist is None:
                hist = {"buckets": [0] * len(_BUCKETS), "sum": 0.0, "count": 0}
                self._histograms[key] = hist
            hist["sum"] += float(value)
            hist["count"] += 1
            for index, bound in enumerate(_BUCKETS):
                if value <= bound:
                    hist["buckets"][index] += 1

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "counters": [
                    {"name": name, "labels": dict(key), "value": value}
                    for (name, key), value in self._counters.items()
                ],
                "gauges": [
                    {"name": name, "labels": dict(key), "value": value}
                    for (name, key), value in self._gauges.items()
                ],
                "histograms": [
                    {
                        "name": name,
                        "labels": dict(key),
                        "sum": hist["sum"],
                        "count": hist["count"],
                        "buckets": dict(zip(_BUCKETS, hist["buckets"])),
                    }
                    for (name, key), hist in self._histograms.items()
                ],
            }

    def render(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = {
                key: {
                    "buckets": list(hist["buckets"]),
                    "sum": hist["sum"],
                    "count": hist["count"],
                }
                for key, hist in self._histograms.items()
            }

        lines: list[str] = []

        grouped: dict[str, list] = defaultdict(list)
        for (name, key), value in counters.items():
            grouped[name].append((key, value))
        for name in sorted(grouped):
            lines.append(f"# HELP {name} {_HELP.get(name, name)}")
            lines.append(f"# TYPE {name} counter")
            for key, value in sorted(grouped[name]):
                lines.append(f"{name}{_fmt_labels(key)} {_num(value)}")

        grouped = defaultdict(list)
        for (name, key), value in gauges.items():
            grouped[name].append((key, value))
        for name in sorted(grouped):
            lines.append(f"# HELP {name} {_HELP.get(name, name)}")
            lines.append(f"# TYPE {name} gauge")
            for key, value in sorted(grouped[name]):
                lines.append(f"{name}{_fmt_labels(key)} {_num(value)}")

        grouped = defaultdict(list)
        for (name, key), hist in histograms.items():
            grouped[name].append((key, hist))
        for name in sorted(grouped):
            lines.append(f"# HELP {name} {_HELP.get(name, name)}")
            lines.append(f"# TYPE {name} histogram")
            for key, hist in sorted(grouped[name]):
                for bound, count in zip(_BUCKETS, hist["buckets"]):
                    label = _fmt_labels_with(key, "le", _num(bound))
                    lines.append(f"{name}_bucket{label} {count}")
                inf = _fmt_labels_with(key, "le", "+Inf")
                lines.append(f"{name}_bucket{inf} {hist['count']}")
                lines.append(f"{name}_sum{_fmt_labels(key)} {_num(hist['sum'])}")
                lines.append(f"{name}_count{_fmt_labels(key)} {hist['count']}")

        return "\n".join(lines)


_registry = MetricsRegistry()


def record_http_request(method: str, path: str, status, duration_ms: float) -> None:
    _registry.inc(
        "veripolicy_http_requests_total",
        {"method": method, "path": path, "status": str(status)},
    )
    _registry.observe("veripolicy_http_request_duration_ms", duration_ms, {"path": path})


def inc_in_flight() -> None:
    _registry.add_gauge("veripolicy_http_requests_in_flight", 1)


def dec_in_flight() -> None:
    _registry.add_gauge("veripolicy_http_requests_in_flight", -1)


def record_pipeline_node(node: str, duration_ms: float) -> None:
    _registry.observe(
        "veripolicy_pipeline_node_duration_ms", duration_ms, {"node": node}
    )


def record_pipeline_total(duration_ms: float) -> None:
    _registry.observe("veripolicy_pipeline_duration_ms", duration_ms)


def record_llm_call(provider: str = "gemini", kind: str = "generate") -> None:
    _registry.inc(
        "veripolicy_llm_calls_total", {"provider": provider, "kind": kind}
    )


def record_guardrail_block(stage: str, rule: str) -> None:
    _registry.inc(
        "veripolicy_guardrail_blocks_total", {"stage": stage, "rule": rule}
    )


def record_dlp_redaction(stage: str, category: str) -> None:
    _registry.inc(
        "veripolicy_dlp_redactions_total", {"stage": stage, "category": category}
    )


def render_prometheus() -> str:
    return _registry.render()


def metrics_snapshot() -> dict:
    return _registry.snapshot()


def security_summary() -> dict:
    """Aggregates Stage 2 guardrail blocks and DLP redactions for /admin telemetry."""
    snap = _registry.snapshot()
    guardrail_by_rule: dict[str, int] = {}
    dlp_by_category: dict[str, int] = {}
    guardrail_total = 0
    dlp_total = 0

    for item in snap.get("counters", []):
        name = item["name"]
        val = int(item["value"])
        labels = item.get("labels", {})
        if name == "veripolicy_guardrail_blocks_total":
            guardrail_total += val
            rule = labels.get("rule", "unknown")
            guardrail_by_rule[rule] = guardrail_by_rule.get(rule, 0) + val
        elif name == "veripolicy_dlp_redactions_total":
            dlp_total += val
            cat = labels.get("category", "unknown")
            dlp_by_category[cat] = dlp_by_category.get(cat, 0) + val

    return {
        "guardrail_blocks_total": guardrail_total,
        "dlp_redactions_total": dlp_total,
        "guardrail_by_rule": guardrail_by_rule,
        "dlp_by_category": dlp_by_category,
    }


def reset_metrics() -> None:
    _registry.reset()
