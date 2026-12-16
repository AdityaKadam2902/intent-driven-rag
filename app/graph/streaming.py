"""
Streaming interface for the query pipeline.
"""
import logging
import time
from typing import Iterator

from app.graph.builder import build_graph
from app.observability.metrics import record_pipeline_node, record_pipeline_total

logger = logging.getLogger(__name__)

ERROR_MESSAGE = "Something went wrong answering that question. Please try again."


def strip_internal_state(state: dict) -> dict:
    """Removes internal `_cache_*` keys before exposing state at API boundaries."""
    return {k: v for k, v in state.items() if not k.startswith("_")}


def _status_after(node: str, update: dict) -> str | None:
    if node in ("check_guardrail", "cache_precheck"):
        return None
    if node == "classify_intention":
        if update.get("intention") in ("informational", "follow_up"):
            return "Searching the SOPs..."
        return None
    if node == "cache_lookup":
        return None if update.get("cache_hit") else "Reading the most relevant sections..."
    if node == "retrieve":
        return "Preparing the answer..."
    if node == "rerank":
        return "Writing the answer..."
    if node == "synthesize":
        return "Verifying answer against sources..."
    if node == "verify_answer" and update.get("verification_passed") is False:
        return "Refining answer for strict accuracy..."
    return None


def stream_answer(
    user_message: str,
    conversation_history: list[dict] | None = None,
    user_role: str | None = None,
) -> Iterator[dict]:
    t0 = time.perf_counter()
    state: dict = {"user_message": user_message, "stream_tokens": True}
    if conversation_history:
        state["conversation_history"] = conversation_history
    if user_role:
        state["user_role"] = user_role

    yield {"type": "status", "message": "Understanding your question..."}

    final: dict = {}
    trace_steps: list[dict] = []
    last_status = "Understanding your question..."
    last_node_ts = t0
    try:
        graph = build_graph()
        for mode, payload in graph.stream(state, stream_mode=["updates", "custom"]):
            if mode == "custom":
                if isinstance(payload, dict) and payload.get("type") == "token":
                    yield {"type": "token", "text": payload["text"]}
            elif mode == "updates":
                for node, update in payload.items():
                    now = time.perf_counter()
                    node_ms = round((now - last_node_ts) * 1000.0, 2)
                    last_node_ts = now
                    update = update or {}
                    final.update(update)

                    summary: dict = {}
                    if "intention" in update:
                        summary["intention"] = update["intention"]
                    if "cache_hit" in update:
                        summary["cache_hit"] = bool(update["cache_hit"])
                        if update.get("cache_layer"):
                            summary["layer"] = update["cache_layer"]
                    if "guardrail_blocked" in update and update["guardrail_blocked"]:
                        summary["blocked"] = update.get("blocked_reason")
                    if "retrieved_chunks" in update:
                        summary["chunks"] = len(update["retrieved_chunks"] or [])
                    if "retrieved_facts" in update:
                        summary["facts"] = len(update["retrieved_facts"] or [])
                    if "verification_passed" in update:
                        summary["verified"] = bool(update["verification_passed"])

                    trace_steps.append(
                        {"node": node, "elapsed_ms": node_ms, "summary": summary}
                    )
                    record_pipeline_node(node, node_ms)

                    status = _status_after(node, update)
                    if status and status != last_status:
                        last_status = status
                        yield {"type": "status", "message": status}

        if not final.get("answer"):
            raise RuntimeError("pipeline finished without an answer")

        latency_ms = int((time.perf_counter() - t0) * 1000)
        record_pipeline_total(latency_ms)
        yield {
            "type": "final",
            "intention": final.get("intention"),
            "answer": final["answer"],
            "confidence": final.get("confidence"),
            "sources": final.get("sources", []),
            "cache_hit": bool(final.get("cache_hit")),
            "verified": bool(final.get("verification_passed", True)),
            "blocked_reason": final.get("blocked_reason"),
            "dlp_redacted": bool(final.get("dlp_redacted")),
            "dlp_categories": final.get("dlp_categories", []),
            "latency_ms": latency_ms,
            "trace": trace_steps,
        }
    except Exception:
        logger.exception("stream_answer failed")
        yield {"type": "error", "message": ERROR_MESSAGE}
