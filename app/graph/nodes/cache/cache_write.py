"""
Cache write-through node - runs after verification on a cache miss.
Never caches Low-confidence answers, DB-outage answers, guardrail blocks,
or empty answers. Scopes entries by `user_role` ACL.
"""
from app.cache.layer0_exact import set_layer0
from app.cache.layer1_semantic import set_layer1
from app.cache.metrics import get_cache_metrics
from app.graph.state import GraphState


def cache_write(state: GraphState) -> dict:
    if (
        state.get("cache_hit")
        or state.get("db_unavailable")
        or state.get("guardrail_blocked")
        or state.get("dlp_redacted")
    ):
        return {}

    answer = state.get("answer")
    if not answer or state.get("confidence") not in ("High", "Medium"):
        return {}

    document_versions = state.get("_cache_document_versions")
    if document_versions is None:
        return {}

    sources = state.get("sources") or []
    contributing_titles = {
        s["document_title"] for s in sources if isinstance(s, dict) and s.get("document_title")
    } or None

    response = {
        "answer": answer,
        "confidence": state.get("confidence"),
        "sources": sources,
        "intention": state.get("intention"),
    }
    query = state.get("resolved_query") or state["user_message"]
    user_role = state.get("user_role")

    if user_role:
        set_layer0(
            query,
            document_versions,
            response,
            contributing_titles=contributing_titles,
            user_role=user_role,
        )
    else:
        set_layer0(
            query,
            document_versions,
            response,
            contributing_titles=contributing_titles,
        )

    query_embedding = state.get("_cache_query_embedding")
    query_entities = state.get("_cache_query_entities")
    if query_embedding is not None and query_entities is not None:
        if user_role:
            set_layer1(
                query_embedding,
                query_entities,
                document_versions,
                response,
                contributing_titles=contributing_titles,
                user_role=user_role,
            )
        else:
            set_layer1(
                query_embedding,
                query_entities,
                document_versions,
                response,
                contributing_titles=contributing_titles,
            )

    get_cache_metrics().record_write()
    return {}
