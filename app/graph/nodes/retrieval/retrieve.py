"""
Retrieve node - runs RRF + entity-boosted + ACL-filtered hybrid chunk search
and structured fact lookup (`sop_facts`).
"""
import logging

import psycopg2

from app.config.engine_config import get_engine_config
from app.graph.state import GraphState
from app.reliability.circuit_breaker import CircuitOpenError
from app.retrieval.retrievers.fact_retriever import search_facts
from app.retrieval.retrievers.hybrid_retriever import hybrid_search

logger = logging.getLogger(__name__)


def retrieve(state: GraphState) -> dict:
    query = state.get("resolved_query") or state["user_message"]
    config = get_engine_config()
    user_role = state.get("user_role")

    search_kwargs: dict = {
        "limit": config.retrieve_top_n,
        "query_vector": state.get("_cache_query_embedding"),
        "query_entities": state.get("_cache_query_entities"),
    }
    if user_role:
        search_kwargs["user_role"] = user_role

    try:
        results = hybrid_search(query, **search_kwargs)
    except CircuitOpenError:
        return {"retrieved_chunks": [], "retrieved_facts": [], "db_unavailable": True}
    except psycopg2.Error as exc:
        logger.warning("Database unavailable during retrieval; degrading gracefully: %s", exc)
        return {"retrieved_chunks": [], "retrieved_facts": [], "db_unavailable": True}

    update: dict = {"retrieved_chunks": results}

    if config.enable_fact_extraction:
        try:
            fact_kwargs: dict = {"limit": config.fact_retrieve_top_n}
            if user_role:
                fact_kwargs["user_role"] = user_role
            facts = search_facts(query, **fact_kwargs)
            if facts:
                update["retrieved_facts"] = facts
        except CircuitOpenError:
            pass
        except Exception as exc:
            logger.warning("Structured fact lookup failed; continuing with chunks: %s", exc)

    return update
