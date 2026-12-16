"""
Layer 1 cache - role-partitioned, binary-packed entity-guarded semantic cache
with vectorized cosine similarity, native Redis TTL on payload values, per-entry
TTL expiration, and per-document version invalidation.

Architecture:
  - Index list (`cache:l1:index:{role}`) stores compact JSON metadata + base64-packed
    float16 vectors (`~2 KB` per 768-d entry), omitting bulky answer payloads.
  - Payload values (`cache:l1:val:{id}`) store the full cached response JSON with
    native Redis EX expiration and are fetched only on a winning match.
"""
import base64
import json
import math
import time
import uuid

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from app.cache.redis_client import get_redis_client, with_redis_breaker
from app.config.engine_config import get_engine_config
from app.reliability.circuit_breaker import CircuitOpenError

LAYER1_INDEX_KEY = "cache:l1:index"
LAYER1_VALUE_PREFIX = "cache:l1:val"
_DECODED_RECORD_CACHE: dict[str, tuple[dict, "np.ndarray | None"]] = {}
_MAX_DECODED_CACHE = 2048


def _normalize_role(user_role: str | None) -> str:
    return (user_role or "*").strip().lower()


def _index_key_for_role(role_scope: str) -> str:
    return f"{LAYER1_INDEX_KEY}:{role_scope}"


def _encode_vector_b64(embedding: list[float]) -> str | None:
    if np is None:
        return None
    arr = np.asarray(embedding, dtype=np.float16)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _decode_vector_bytes(vec_b64: str) -> bytes:
    return base64.b64decode(vec_b64.encode("ascii"))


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
    source_versions = entry.get("sv") if "sv" in entry else entry.get("source_versions")
    if source_versions is not None:
        known_titles = entry.get("kt") if "kt" in entry else entry.get("known_titles")
        if known_titles is not None and set(known_titles) != set(current_versions.keys()):
            return False
        return all(current_versions.get(t) == v for t, v in source_versions.items())
    return entry.get("document_versions") == current_versions


def _resolve_response(client, entry: dict) -> dict | None:
    if "response" in entry:
        return entry["response"]
    val_id = entry.get("id")
    if not val_id:
        return None
    try:
        raw_val = with_redis_breaker(client.get, f"{LAYER1_VALUE_PREFIX}:{val_id}")
    except (CircuitOpenError, Exception):
        return None
    if not raw_val:
        return None
    try:
        return json.loads(raw_val)
    except Exception:
        return None


def _parse_raw_record(raw: str) -> tuple[dict, "np.ndarray | None"] | None:
    cached = _DECODED_RECORD_CACHE.get(raw)
    if cached is not None:
        return cached
    vec_arr = None
    try:
        if "\t" in raw:
            meta_raw, vec_b64 = raw.split("\t", 1)
            entry = json.loads(meta_raw)
            if np is not None:
                vec_arr = np.frombuffer(_decode_vector_bytes(vec_b64), dtype=np.float16).astype(np.float32)
        else:
            entry = json.loads(raw)
            if np is not None:
                raw_vec = entry.get("embedding")
                if "v" in entry:
                    vec_arr = np.frombuffer(_decode_vector_bytes(entry["v"]), dtype=np.float32)
                elif raw_vec is not None:
                    vec_arr = np.asarray(raw_vec, dtype=np.float32)
    except Exception:
        return None
    if len(_DECODED_RECORD_CACHE) >= _MAX_DECODED_CACHE:
        _DECODED_RECORD_CACHE.clear()
    pair = (entry, vec_arr)
    _DECODED_RECORD_CACHE[raw] = pair
    return pair


def get_layer1(
    query_embedding: list[float],
    query_entities: dict,
    document_versions: dict[str, str],
    user_role: str | None = None,
) -> dict | None:
    config = get_engine_config()
    now = time.time()
    max_age = config.cache_ttl_seconds
    role_scope = _normalize_role(user_role)
    role_key = _index_key_for_role(role_scope)
    client = get_redis_client()

    try:
        raw_entries = with_redis_breaker(client.lrange, role_key, 0, -1)
        if not raw_entries:
            raw_entries = with_redis_breaker(client.lrange, LAYER1_INDEX_KEY, 0, -1)
    except (CircuitOpenError, Exception):
        return None

    q_people = set(query_entities.get("people", []))
    q_roles = set(query_entities.get("roles", []))
    q_topics = set(query_entities.get("topics", []))
    cur_titles = set(document_versions.keys())

    candidates: list[dict] = []
    cand_vecs: list = []
    for raw in raw_entries:
        parsed = _parse_raw_record(raw)
        if parsed is None:
            continue
        entry, vec_arr = parsed

        if entry.get("r", entry.get("user_role", "*")) != role_scope:
            continue

        cached_at = entry.get("ts", entry.get("cached_at"))
        if cached_at is not None and (now - float(cached_at)) > max_age:
            continue

        sv = entry.get("sv") if "sv" in entry else entry.get("source_versions")
        if sv is not None:
            kt = entry.get("kt") if "kt" in entry else entry.get("known_titles")
            if kt is not None and set(kt) != cur_titles:
                continue
            if not all(document_versions.get(t) == v for t, v in sv.items()):
                continue
        elif entry.get("document_versions") != document_versions:
            continue

        ee = entry.get("e", entry.get("entities", {}))
        if (
            set(ee.get("people", [])) != q_people
            or set(ee.get("roles", [])) != q_roles
            or set(ee.get("topics", [])) != q_topics
        ):
            continue

        candidates.append(entry)
        cand_vecs.append(vec_arr)

    if not candidates:
        return None

    if np is not None and len(candidates) > 1:
        q = np.asarray(query_embedding, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return None
        mat = np.vstack(cand_vecs)
        norms = np.linalg.norm(mat, axis=1) * q_norm
        sims = np.where(norms > 0, (mat @ q) / np.where(norms > 0, norms, 1.0), 0.0)
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        if best_score < config.cache_semantic_similarity_threshold:
            return None
        resolved = _resolve_response(client, candidates[best_idx])
        if resolved is not None:
            return resolved
        for idx in np.argsort(sims)[::-1]:
            i = int(idx)
            if i == best_idx:
                continue
            if float(sims[i]) < config.cache_semantic_similarity_threshold:
                return None
            resolved = _resolve_response(client, candidates[i])
            if resolved is not None:
                return resolved
        return None

    best_score = 0.0
    best_entry = None
    for idx, entry in enumerate(candidates):
        vec = cand_vecs[idx]
        if vec is not None:
            score = _cosine_similarity(query_embedding, vec)
        else:
            score = _cosine_similarity(query_embedding, entry["embedding"])
        if score >= config.cache_semantic_similarity_threshold and score > best_score:
            best_score = score
            best_entry = entry
    return _resolve_response(client, best_entry) if best_entry is not None else None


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

    role_scope = _normalize_role(user_role)
    role_key = _index_key_for_role(role_scope)
    config = get_engine_config()
    vec_b64 = _encode_vector_b64(query_embedding)
    entry_id = uuid.uuid4().hex

    index_entry: dict = {
        "id": entry_id,
        "e": query_entities,
        "sv": source_versions,
        "kt": sorted(document_versions.keys()),
        "r": role_scope,
        "ts": time.time(),
    }
    if vec_b64 is not None:
        packed_index_record = f"{json.dumps(index_entry)}\t{vec_b64}"
    else:
        index_entry["embedding"] = query_embedding
        packed_index_record = json.dumps(index_entry)

    try:
        client = get_redis_client()
        with_redis_breaker(
            client.set,
            f"{LAYER1_VALUE_PREFIX}:{entry_id}",
            json.dumps(response),
            ex=config.cache_ttl_seconds,
        )
        with_redis_breaker(client.lpush, role_key, packed_index_record)
        with_redis_breaker(client.ltrim, role_key, 0, max_index_size - 1)
        with_redis_breaker(client.expire, role_key, config.cache_ttl_seconds)
    except (CircuitOpenError, Exception):
        pass
