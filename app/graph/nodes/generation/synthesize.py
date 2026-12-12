"""
Synthesis node - writes the final answer from the top reranked chunks,
with citations, and computes a confidence level from real retrieval
signals.

Circuit breaker: if Gemini is down when synthesis is attempted, this
returns a graceful, honest fallback answer - the retrieved sources
themselves, without an AI-written summary - instead of raising and
letting a raw error surface in the UI (the exact "Something went
wrong answering that question" failure mode this is meant to prevent).
The user still gets something useful: real source links, just not an
AI-composed paragraph. Confidence is explicitly "Low" in this case,
since no synthesis/verification happened.
"""
import logging

from app.config.engine_config import get_engine_config
from app.graph.state import GraphState
from app.llm.gemini import DEFAULT_MODEL, generate_content_safe, generate_content_stream_safe
from app.reliability.circuit_breaker import CircuitOpenError

logger = logging.getLogger(__name__)


SYNTHESIS_PROMPT = """Answer the user's question using ONLY the information in the excerpts below. Do not use any outside knowledge. If the excerpts don't actually answer the question, say so plainly rather than guessing.

When you state a specific fact (a number, an approver's name, a rule), make sure it's exactly what the excerpt says - don't soften or generalize an exact requirement (for example, if an excerpt says two people must BOTH approve something, don't write that either one alone can).

Question: {question}

Excerpts:
{excerpts}

Write a clear, direct answer.
"""


def _format_excerpts(chunks) -> str:
    parts = []
    for i, c in enumerate(chunks):
        parts.append(
            f"[{i + 1}] From \"{c.document_title}\" ({c.heading_path}):\n{c.content}"
        )
    return "\n\n".join(parts)


def _compute_confidence(chunks) -> str:
    if not chunks:
        return "Low"
    config = get_engine_config()
    top_score = chunks[0].combined_score
    if top_score >= config.high_confidence_threshold:
        return "High"
    if top_score >= config.medium_confidence_threshold:
        return "Medium"
    return "Low"


def _dedupe_sources(chunks) -> list[dict]:
    seen = set()
    sources = []
    for c in chunks:
        key = (c.document_title, c.document_version, c.heading_path)
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "document_title": c.document_title,
            "document_version": c.document_version,
            "heading_path": c.heading_path,
        })
    return sources


def _degraded_answer(sources) -> dict:
    """Gemini unavailable: hand back the retrieved sources directly,
    honestly labelled, instead of an error. Never cached (Low)."""
    source_list = "\n".join(f"- {s['document_title']} ({s['heading_path']})" for s in sources)
    return {
        "answer": "I'm having trouble generating a written answer "
        "right now, but here are the SOP sections most relevant to "
        "your question - you can check them directly:\n" + source_list,
        "confidence": "Low",
        "sources": sources,
    }


def _stream_writer():
    """LangGraph's custom-stream writer; a harmless no-op when the
    graph isn't being streamed (or when called outside a graph run)."""
    try:
        from langgraph.config import get_stream_writer

        return get_stream_writer()
    except Exception:
        return lambda _event: None


def _synthesize_streaming(prompt, chunks, sources) -> dict:
    """Same result as the non-streaming path, but pushes each piece of
    text to the client the moment Gemini produces it."""
    write = _stream_writer()
    try:
        stream = generate_content_stream_safe(model=DEFAULT_MODEL, contents=prompt)
    except Exception:
        # CircuitOpenError, or a raw API failure before the breaker
        # trips (rate limit, auth, network). Log it - a config error
        # (e.g. missing key) must not hide behind the friendly message.
        logger.warning("Gemini streaming could not start; using degraded answer", exc_info=True)
        return _degraded_answer(sources)

    parts = []
    try:
        for piece in stream:
            text = getattr(piece, "text", None) or ""
            if text:
                parts.append(text)
                write({"type": "token", "text": text})
    except Exception:
        logger.warning("Gemini stream failed mid-answer", exc_info=True)
        partial = "".join(parts)
        if not partial:
            return _degraded_answer(sources)
        return {
            "answer": partial + "\n\n(The response was cut off - please ask again.)",
            "confidence": "Low",   # Low = never cached
            "sources": sources,
        }

    answer = "".join(parts)
    if not answer:
        return _degraded_answer(sources)
    return {"answer": answer, "confidence": _compute_confidence(chunks), "sources": sources}


def synthesize(state: GraphState) -> dict:
    chunks = state.get("retrieved_chunks", [])

    if state.get("db_unavailable"):
        # Distinct from the "SOPs don't cover this" case below - this
        # is "we couldn't even check," not "we checked and found
        # nothing." Conflating the two would be misleading: a user
        # reading "I don't have information on this" during a real DB
        # outage would reasonably (and wrongly) conclude the topic
        # just isn't documented anywhere.
        return {
            "answer": "The system is temporarily unable to search the "
            "SOPs right now - this looks like a database connectivity "
            "issue, not a gap in the documentation. Please try again "
            "in a moment.",
            "confidence": "Low",
            "sources": [],
        }

    if not chunks:
        return {
            "answer": "I don't have information on this in the SOPs I "
            "can search. You may want to check with HR or your Team "
            "Lead directly.",
            "confidence": "Low",
            "sources": [],
        }

    query = state.get("resolved_query") or state["user_message"]
    excerpts = _format_excerpts(chunks)
    sources = _dedupe_sources(chunks)
    prompt = SYNTHESIS_PROMPT.format(question=query, excerpts=excerpts)

    if state.get("stream_tokens"):
        return _synthesize_streaming(prompt, chunks, sources)

    try:
        response = generate_content_safe(model=DEFAULT_MODEL, contents=prompt)
    except CircuitOpenError:
        return _degraded_answer(sources)

    return {
        "answer": response.text,
        "confidence": _compute_confidence(chunks),
        "sources": sources,
    }
