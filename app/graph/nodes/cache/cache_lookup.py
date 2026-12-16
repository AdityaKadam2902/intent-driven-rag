"""
Cache lookup node - checks Layer 0 (exact match) then Layer 1 (entity-guarded
semantic) within the caller's ACL role scope.
"""
from concurrent.futures import ThreadPoolExecutor

from app.cache.layer0_exact import get_layer0
from app.cache.layer1_semantic import get_layer1
from app.cache.metrics import get_cache_metrics
from app.config.engine_config import get_engine_config
from app.graph.state import GraphState
from app.ingestion.embeddings.embedder import embed_query
from app.repositories.document_versions import get_all_document_versions


def _extract_query_entities(query: str) -> dict:
    config = get_engine_config()
    if config.enable_deterministic_query_entities:
        from app.ingestion.processors.entity_tagger import extract_query_entities_deterministic

        tags = extract_query_entities_deterministic(query)
    else:
        from app.ingestion.processors.entity_tagger import tag_entities

        tags = tag_entities(query)
    return {
        "people": tags.people,
        "roles": tags.roles,
        "topics": tags.fine_grained_topics,
    }


def _build_hit_update(state: GraphState, hit: dict) -> dict:
    # Preserve the current turn's classified intention (e.g. 'follow_up')
    # rather than letting a previously cached standalone 'informational' hit overwrite it.
    if state.get("intention"):
        return {"cache_hit": True, **{k: v for k, v in hit.items() if k != "intention"}}
    return {"cache_hit": True, **hit}


def cache_lookup(state: GraphState) -> dict:
    query = state.get("resolved_query") or state["user_message"]
    user_role = state.get("user_role")
    metrics = get_cache_metrics()

    document_versions = state.get("_cache_document_versions")
    if document_versions is None:
        try:
            document_versions = (
                get_all_document_versions(user_role=user_role)
                if user_role
                else get_all_document_versions()
            )
        except Exception:
            metrics.record_bypass()
            return {"cache_hit": False}

    l0 = (
        get_layer0(query, document_versions, user_role=user_role)
        if user_role
        else get_layer0(query, document_versions)
    )
    if l0 is not None:
        metrics.record_hit("l0")
        return _build_hit_update(state, l0)

    miss: dict = {"cache_hit": False, "_cache_document_versions": document_versions}

    with ThreadPoolExecutor(max_workers=2) as pool:
        embedding_future = pool.submit(embed_query, query)
        entities_future = pool.submit(_extract_query_entities, query)

    query_embedding = query_entities = None
    try:
        query_embedding = embedding_future.result()
    except Exception:
        pass
    try:
        query_entities = entities_future.result()
    except Exception:
        pass

    if query_embedding is not None:
        miss["_cache_query_embedding"] = query_embedding
    if query_embedding is None or query_entities is None:
        metrics.record_miss()
        return miss

    l1 = (
        get_layer1(query_embedding, query_entities, document_versions, user_role=user_role)
        if user_role
        else get_layer1(query_embedding, query_entities, document_versions)
    )
    if l1 is not None:
        metrics.record_hit("l1")
        return _build_hit_update(state, l1)

    metrics.record_miss()
    miss["_cache_query_entities"] = query_entities
    return miss
