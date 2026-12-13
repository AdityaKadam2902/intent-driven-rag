"""
Layer 1 cache - entity-guarded semantic match with vectorized cosine
similarity, per-entry TTL expiration, per-document version invalidation,
and role-ACL isolation.
"""
import json
import math
import time

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from app.cache.redis_client import get_redis_client, with_redis_breaker
from app.config.engine_config import get_engine_config
from app.reliability.circuit_breaker import CircuitOpenError

LAYER1_INDEX_KEY = "cache:l1:index"


def _normalize_role(user_role: str | None) -> str:
    return (user_role or "*").strip().lower()


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if np is not None:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom == 0.0:
            return 0.0
        return float(np.dot(va, vb) / denom)
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def _entities_match(entities_a: dict, entities_b: dict) -> bool:
    for key in ("people", "roles", "topics"):
        if set(entities_a.get(key, [])) != set(entities_b.get(key, [])):
            return False
    return True


def _entry_versions_valid(entry: dict, current_versions: dict[str, str]) -> bool:
    source_versions = entry.get("source_versions")
    if source_versions is not None:
        known_titles = entry.get("known_titles")
        if known_titles is not None and set(known_titles) != set(current_versions.keys()):
            return False
        return all(current_versions.get(t) == v for t, v in source_versions.items())
    return entry.get("document_versions") == current_versions


def get_layer1(
    query_embedding: list[float],
    query_entities: dict,
    document_versions: dict[str, str],
    user_role: str | None = None,
) -> dict | None:
    config = get_engine_config()
    now = time.time()
    role_scope = _normalize_role(user_role)

    try:
        raw_entries = with_redis_breaker(get_redis_client().lrange, LAYER1_INDEX_KEY, 0, -1)
    except (CircuitOpenError, Exception):
        return None

    candidates: list[dict] = []
    for raw in raw_entries:
        try:
            entry = json.loads(raw)
        except Exception:
            continue

        if entry.get("user_role", "*") != role_scope:
            continue

        cached_at = entry.get("cached_at")
        if cached_at is not None and (now - float(cached_at)) > config.cache_ttl_seconds:
            continue

        if not _entry_versions_valid(entry, document_versions):
            continue

        if not _entities_match(query_entities, entry.get("entities", {})):
            continue

        candidates.append(entry)

    if not candidates:
        return None

    if np is not None and len(candidates) > 1:
        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return None
        mat = np.asarray([c["embedding"] for c in candidates], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1) * q_norm
        sims = np.where(norms > 0, (mat @ q) / np.where(norms > 0, norms, 1.0), 0.0)
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        if best_score >= config.cache_semantic_similarity_threshold:
            return candidates[best_idx]["response"]
        return None

    best_score = 0.0
    best_response = None
    for entry in candidates:
        score = _cosine_similarity(query_embedding, entry["embedding"])
        if score >= config.cache_semantic_similarity_threshold and score > best_score:
            best_score = score
            best_response = entry["response"]
    return best_response


def set_layer1(
    query_embedding: list[float],
    query_entities: dict,
    document_versions: dict[str, str],
    response: dict,
    max_index_size: int = 500,
    contributing_titles: set[str] | list[str] | None = None,
    user_role: str | None = None,
) -> None:
    if contributing_titles:
        source_versions = {
            t: document_versions[t]
            for t in contributing_titles
            if t in document_versions
        }
    else:
        source_versions = dict(document_versions)

    entry = {
        "embedding": query_embedding,
        "entities": query_entities,
        "document_versions": document_versions,
        "source_versions": source_versions,
        "known_titles": sorted(document_versions.keys()),
        "user_role": _normalize_role(user_role),
        "response": response,
        "cached_at": time.time(),
    }
    try:
        client = get_redis_client()
        with_redis_breaker(client.lpush, LAYER1_INDEX_KEY, json.dumps(entry))
        with_redis_breaker(client.ltrim, LAYER1_INDEX_KEY, 0, max_index_size - 1)
        config = get_engine_config()
        with_redis_breaker(client.expire, LAYER1_INDEX_KEY, config.cache_ttl_seconds)
    except (CircuitOpenError, Exception):
        pass
