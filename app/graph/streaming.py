"""
Streaming interface for the query pipeline - what the web layer calls
so the user sees progress and text as it happens instead of staring at
a frozen page until the whole answer is ready.

    for event in stream_answer("who approves WFH requests", history):
        ...

Yields plain dicts, in this order:
  {"type": "status", "message": "Searching the SOPs..."}   (0..n, progress)
  {"type": "token",  "text": "Both the Team"}               (0..n, answer text as it is written)
  {"type": "final",  "intention", "answer", "confidence", "sources", "cache_hit"}
or, if something unexpected breaks:
  {"type": "error",  "message": "..."}                      (always the last event)

Rules the consumer can rely on:
  * `final.answer` is authoritative. Cache hits and direct replies
    (greetings, "I can't do that" etc.) produce NO token events - the
    full answer arrives only in `final`. Render `final.answer`.
  * Exactly one of `final` / `error` ends the stream; the generator
    never raises, so a streaming HTTP response can't die half-way.
  * Persist the turn (chat_turns) from `final`, not from the tokens.
"""
import logging
from typing import Iterator

from app.graph.builder import build_graph

logger = logging.getLogger(__name__)

ERROR_MESSAGE = "Something went wrong answering that question. Please try again."


def _status_after(node: str, update: dict) -> str | None:
    """Status line to show once `node` has finished (describes what is
    happening NEXT). Returns None when nothing meaningful is pending."""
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
    return None


def stream_answer(user_message: str, conversation_history: list[dict] | None = None) -> Iterator[dict]:
    state: dict = {"user_message": user_message, "stream_tokens": True}
    if conversation_history:
        state["conversation_history"] = conversation_history

    yield {"type": "status", "message": "Understanding your question..."}

    final: dict = {}
    last_status = "Understanding your question..."
    try:
        graph = build_graph()
        for mode, payload in graph.stream(state, stream_mode=["updates", "custom"]):
            if mode == "custom":
                if isinstance(payload, dict) and payload.get("type") == "token":
                    yield {"type": "token", "text": payload["text"]}
            elif mode == "updates":
                for node, update in payload.items():
                    update = update or {}
                    final.update(update)
                    status = _status_after(node, update)
                    if status and status != last_status:
                        last_status = status
                        yield {"type": "status", "message": status}

        if not final.get("answer"):
            raise RuntimeError("pipeline finished without an answer")

        yield {
            "type": "final",
            "intention": final.get("intention"),
            "answer": final["answer"],
            "confidence": final.get("confidence"),
            "sources": final.get("sources", []),
            "cache_hit": bool(final.get("cache_hit")),
        }
    except Exception:
        logger.exception("stream_answer failed")
        yield {"type": "error", "message": ERROR_MESSAGE}
