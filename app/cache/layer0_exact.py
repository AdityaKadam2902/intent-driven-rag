"""
Layer 0 exact-match cache with per-document invalidation and role-ACL isolation.
"""
import hashlib
import json

from app.cache.redis_client import get_redis_client, with_redis_breaker
from app.config.engine_config import get_engine_config
from app.reliability.circuit_breaker import CircuitOpenError

LAYER0_KEY_PREFIX = "cache:l0"


def _normalize_query(query: str) -> str:
    return " ".join(query.lower().strip().split())


def _normalize_role(user_role: str | None) -> str:
    return (user_role or "*").strip().lower()


def build_layer0_key(
    query: str,
    document_versions: dict[str, str],
    user_role: str | None = None,
) -> str:
    normalized = _normalize_query(query)
    versions_str = json.dumps(dict(sorted(document_versions.items())))
    role_scope = _normalize_role(user_role)
    combined = f"{role_scope}|{normalized}|{versions_str}"
    digest = hashlib.sha256(combined.encode()).hexdigest()
    return f"{LAYER0_KEY_PREFIX}:{digest}"


def build_layer0_query_key(query: str, user_role: str | None = None) -> str:
    """Query + role key used for per-document version validation on read."""
    normalized = _normalize_query(query)
    role_scope = _normalize_role(user_role)
    digest = hashlib.sha256(f"{role_scope}|{normalized}".encode()).hexdigest()
    return f"{LAYER0_KEY_PREFIX}:q:{digest}"


def _entry_is_valid(entry: dict, current_versions: dict[str, str]) -> bool:
    known_titles = entry.get("known_titles")
    if known_titles is not None and set(known_titles) != set(current_versions.keys()):
        return False
    source_versions = entry.get("source_versions")
    if not source_versions:
        return False
    return all(current_versions.get(t) == v for t, v in source_versions.items())


def layer0_payload_is_valid(payload: dict, current_versions: dict[str, str]) -> bool:
    return _entry_is_valid(payload, current_versions)


def get_layer0_payload(query: str, user_role: str | None = None) -> dict | None:
    """Fetch a cache payload without hitting Postgres for versions.

    Callers that only need to know whether a candidate exists can skip the
    document-version query entirely, avoiding a DB round trip on every
    first-turn request. Validate with `layer0_payload_is_valid` once versions
    are available."""
    key = build_layer0_query_key(query, user_role=user_role)
    try:
        raw = with_redis_breaker(get_redis_client().get, key)
    except (CircuitOpenError, Exception):
        return None
    if raw is None:
        return None

    try:
        payload = json.loads(raw)
    except Exception:
        return None

    if not isinstance(payload, dict) or "response" not in payload:
        return None
    return payload


def get_layer0(
    query: str,
    document_versions: dict[str, str],
    user_role: str | None = None,
) -> dict | None:
    payload = get_layer0_payload(query, user_role=user_role)
    if payload is None or not _entry_is_valid(payload, document_versions):
        return None
    return payload["response"]


def set_layer0(
    query: str,
    document_versions: dict[str, str],
    response: dict,
    contributing_titles: set[str] | list[str] | None = None,
    user_role: str | None = None,
) -> None:
    key = build_layer0_query_key(query, user_role=user_role)
    config = get_engine_config()

    if contributing_titles:
        source_versions = {
            t: document_versions[t]
            for t in contributing_titles
            if t in document_versions
        }
    else:
        source_versions = dict(document_versions)

    payload = {
        "response": response,
        "source_versions": source_versions,
        "known_titles": sorted(document_versions.keys()),
        "user_role": _normalize_role(user_role),
    }
    try:
        with_redis_breaker(
            get_redis_client().set,
            key,
            json.dumps(payload),
            ex=config.cache_ttl_seconds,
        )
    except (CircuitOpenError, Exception):
        pass
