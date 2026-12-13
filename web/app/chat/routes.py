import inspect
import json
import logging
import time
import uuid

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse

from app.graph.streaming import stream_answer
from web.app.assistants.registry import get_assistant
from web.app.auth.audit import record_audit_event
from web.app.auth.csrf import verify_csrf
from web.app.auth.session import chat_session_id, current_role
from web.app.chat.feedback import record_feedback
from web.app.chat.history import (
    append_assistant_turn,
    append_user_turn,
    clear_history,
    get_conversation_history,
    get_display_turns,
)
from web.app.dependencies import require_login
from web.app.templating import render_markdown, templates

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat")


@router.get("/{assistant_id}")
def chat_page(
    request: Request,
    assistant_id: str,
    _user_id: str = Depends(require_login),
):
    try:
        assistant = get_assistant(assistant_id)
    except ValueError:
        return RedirectResponse(url="/", status_code=303)

    session_id = chat_session_id(request)
    turns = get_display_turns(session_id, assistant_id)

    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "assistant": assistant,
            "turns": turns,
            "error": None,
        },
    )


@router.post("/{assistant_id}/clear", dependencies=[Depends(verify_csrf)])
def chat_clear(
    request: Request,
    assistant_id: str,
    _user_id: str = Depends(require_login),
):
    session_id = chat_session_id(request)
    clear_history(session_id, assistant_id)
    return RedirectResponse(url=f"/chat/{assistant_id}", status_code=303)


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def _call_stream(stream_fn, message: str, history: list[dict], user_role: str):
    sig = inspect.signature(stream_fn)
    if "user_role" in sig.parameters:
        return stream_fn(message, history, user_role=user_role)
    return stream_fn(message, history)


def _call_append_user(session_id: str, assistant_id: str, message: str, user_id: str, trace_id: str):
    sig = inspect.signature(append_user_turn)
    if "user_id" in sig.parameters:
        return append_user_turn(session_id, assistant_id, message, user_id=user_id, trace_id=trace_id)
    return append_user_turn(session_id, assistant_id, message)


def _call_append_assistant(
    session_id: str,
    assistant_id: str,
    *,
    content: str,
    confidence: str | None,
    sources: list | None,
    intention: str | None,
    user_id: str,
    trace_id: str,
    latency_ms: int | None,
):
    sig = inspect.signature(append_assistant_turn)
    kwargs = {
        "content": content,
        "confidence": confidence,
        "sources": sources,
        "intention": intention,
    }
    if "user_id" in sig.parameters:
        kwargs["user_id"] = user_id
        kwargs["trace_id"] = trace_id
        kwargs["latency_ms"] = latency_ms
    return append_assistant_turn(session_id, assistant_id, **kwargs)


@router.post("/{assistant_id}/stream", dependencies=[Depends(verify_csrf)])
def chat_stream(
    request: Request,
    assistant_id: str,
    message: str = Form(...),
    user_id: str = Depends(require_login),
):
    try:
        assistant = get_assistant(assistant_id)
    except ValueError:
        return JSONResponse({"error": "Unknown assistant."}, status_code=404)

    message = message.strip()
    if not message:
        return JSONResponse({"error": "Message is empty."}, status_code=400)

    session_id = chat_session_id(request)
    user_role = current_role(request)
    trace_id = str(uuid.uuid4())

    try:
        history = get_conversation_history(session_id, assistant_id)
        _call_append_user(session_id, assistant_id, message, user_id=user_id, trace_id=trace_id)
    except Exception:
        logger.exception("chat_stream: could not read/write conversation history")
        return JSONResponse(
            {"error": "Could not load the conversation. Please try again."}, status_code=503
        )

    stream_fn = (
        stream_answer
        if assistant_id == "sop_assistant" and stream_answer is not None
        else (assistant.stream_answer or stream_answer)
    )

    def event_stream():
        for event in _call_stream(stream_fn, message, history, user_role):
            if event["type"] == "final":
                try:
                    _call_append_assistant(
                        session_id,
                        assistant_id,
                        content=event["answer"],
                        confidence=event["confidence"],
                        sources=event["sources"],
                        intention=event["intention"],
                        user_id=user_id,
                        trace_id=trace_id,
                        latency_ms=event.get("latency_ms"),
                    )
                except Exception:
                    logger.exception("chat_stream: could not save assistant turn")

                record_audit_event(
                    trace_id=trace_id,
                    user_id=user_id,
                    user_role=user_role,
                    session_id=session_id,
                    assistant_id=assistant_id,
                    query_preview=message,
                    intention=event.get("intention"),
                    cache_hit=event.get("cache_hit"),
                    confidence=event.get("confidence"),
                    latency_ms=event.get("latency_ms"),
                    blocked_reason=event.get("blocked_reason"),
                )
                event = {
                    **event,
                    "trace_id": trace_id,
                    "answer_html": str(render_markdown(event["answer"])),
                }
            yield _sse(event)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{assistant_id}", dependencies=[Depends(verify_csrf)])
def chat_ask(
    request: Request,
    assistant_id: str,
    message: str = Form(...),
    user_id: str = Depends(require_login),
):
    try:
        assistant = get_assistant(assistant_id)
    except ValueError:
        return RedirectResponse(url="/", status_code=303)

    session_id = chat_session_id(request)
    user_role = current_role(request)
    trace_id = str(uuid.uuid4())
    message = message.strip()

    error = None
    if message:
        history = get_conversation_history(session_id, assistant_id)
        _call_append_user(session_id, assistant_id, message, user_id=user_id, trace_id=trace_id)

        try:
            t0 = time.perf_counter()
            graph = assistant.build_graph()
            result = graph.invoke(
                {
                    "user_message": message,
                    "conversation_history": history,
                    "user_role": user_role,
                }
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            _call_append_assistant(
                session_id,
                assistant_id,
                content=result.get("answer", ""),
                confidence=result.get("confidence"),
                sources=result.get("sources"),
                intention=result.get("intention"),
                user_id=user_id,
                trace_id=trace_id,
                latency_ms=latency_ms,
            )
            record_audit_event(
                trace_id=trace_id,
                user_id=user_id,
                user_role=user_role,
                session_id=session_id,
                assistant_id=assistant_id,
                query_preview=message,
                intention=result.get("intention"),
                cache_hit=result.get("cache_hit"),
                confidence=result.get("confidence"),
                latency_ms=latency_ms,
                blocked_reason=result.get("blocked_reason"),
            )
        except Exception:
            logger.exception("chat_ask: graph invocation failed for %r", assistant_id)
            error = "Something went wrong answering that question. Please try again."

    turns = get_display_turns(session_id, assistant_id)

    return templates.TemplateResponse(
        request,
        "chat.html",
        {
            "assistant": assistant,
            "turns": turns,
            "error": error,
        },
    )


@router.post("/{assistant_id}/feedback", dependencies=[Depends(verify_csrf)])
def submit_feedback(
    request: Request,
    assistant_id: str,
    rating: str = Form(...),
    trace_id: str = Form(""),
    question: str = Form(""),
    answer_preview: str = Form(""),
    note: str = Form(""),
    user_id: str = Depends(require_login),
):
    try:
        get_assistant(assistant_id)
    except ValueError:
        return JSONResponse({"error": "Unknown assistant."}, status_code=404)

    try:
        feedback_id = record_feedback(
            trace_id=trace_id or None,
            session_id=chat_session_id(request),
            assistant_id=assistant_id,
            user_id=user_id,
            rating=rating,
            question=question,
            answer_preview=answer_preview,
            note=note,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception:
        return JSONResponse({"error": "Failed to store feedback."}, status_code=503)

    return JSONResponse({"ok": True, "id": feedback_id, "rating": rating})
