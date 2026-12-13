"""
Generation, routing, calibration, and operational latency metrics.
"""
from collections import Counter
import re
import statistics

_CITATION_RE = re.compile(r"\[(?:F?\d+)\]")


def citation_coverage(answer: str) -> float:
    """1.0 if answer contains at least one inline citation [1] or [F1], else 0.0."""
    return 1.0 if _CITATION_RE.search(answer or "") else 0.0


def token_grounding_ratio(answer: str, source_texts: list[str]) -> float:
    """Computes fraction of non-trivial content tokens in `answer` that appear
    in `source_texts` (lightweight lexical faithfulness proxy)."""
    stopwords = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was",
        "were", "will", "can", "may", "not", "only", "must", "should", "have",
        "has", "had", "into", "your", "their", "about", "they", "them", "been",
    }
    ans_tokens = [
        t for t in re.findall(r"[a-z0-9]+", (answer or "").lower())
        if len(t) >= 3 and t not in stopwords
    ]
    if not ans_tokens:
        return 1.0
    src_vocab = set(re.findall(r"[a-z0-9]+", " ".join(source_texts).lower()))
    supported = sum(1 for t in ans_tokens if t in src_vocab)
    return supported / len(ans_tokens)


def intent_macro_f1(y_true: list[str], y_pred: list[str]) -> dict:
    """Computes macro F1 and per-label precision/recall/F1."""
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return {"macro_f1": 1.0, "accuracy": 1.0, "per_label": {}}

    correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
    per_label = {}
    f1s = []
    for lbl in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp == lbl)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lbl and yp == lbl)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lbl and yp != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_label[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": Counter(y_true)[lbl],
        }
        if Counter(y_true)[lbl] > 0:
            f1s.append(f1)

    return {
        "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "accuracy": round(correct / len(y_true), 4) if y_true else 0.0,
        "per_label": per_label,
    }


def confidence_calibration(records: list[dict]) -> dict:
    """Aggregates pass rate by predicted confidence level ('High', 'Medium', 'Low')."""
    buckets: dict[str, list[bool]] = {"High": [], "Medium": [], "Low": []}
    for r in records:
        conf = r.get("confidence")
        if conf in buckets:
            buckets[conf].append(bool(r.get("passed")))
    out = {}
    for conf, vals in buckets.items():
        out[conf] = {
            "count": len(vals),
            "accuracy": round(sum(vals) / len(vals), 4) if vals else None,
        }
    return out


def latency_percentiles(latencies_ms: list[float]) -> dict:
    if not latencies_ms:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    ordered = sorted(latencies_ms)
    p95_idx = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "count": len(ordered),
        "mean_ms": round(statistics.mean(ordered), 2),
        "p50_ms": round(statistics.median(ordered), 2),
        "p95_ms": round(ordered[p95_idx], 2),
    }
