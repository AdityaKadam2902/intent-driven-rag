"""
Pre-intent Layer 0 exact cache node with ACL role scoping.
"""
from app.cache.layer0_exact import get_layer0_payload, layer0_payload_is_valid
from app.cache.metrics import get_cache_metrics
from app.config.engine_config import get_engine_config
from app.graph.state import GraphState
from app.repositories.document_versions import get_all_document_versions


def cache_precheck(state: GraphState) -> dict:
    config = get_engine_config()
    if not config.enable_pre_intent_cache or state.get("conversation_history"):
        return {"cache_hit": False}

    user_role = state.get("user_role")
    payload = get_layer0_payload(state["user_message"], user_role=user_role)
    if payload is None:
        return {"cache_hit": False}

    try:
        document_versions = (
            get_all_document_versions(user_role=user_role)
            if user_role
            else get_all_document_versions()
        )
    except Exception:
        return {"cache_hit": False}

    if layer0_payload_is_valid(payload, document_versions):
        get_cache_metrics().record_hit("l0_precheck")
        response = payload["response"]
        return {
            "cache_hit": True,
            "intention": response.get("intention", "informational"),
            **response,
        }

    return {"cache_hit": False, "_cache_document_versions": document_versions}
