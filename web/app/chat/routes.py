import json
import logging

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
_ALLOWED_TAGS = ["p", "strong", "em", "ul", "ol", "li", "br", "code", "pre", "a"]
_ALLOWED_ATTRS = {"a": ["href", "title", "rel"]}

from app.graph.streaming import stream_answer
from web.app.assistants.registry import get_assistant
from web.app.auth.session import chat_session_id
from web.app.chat.history import (
    append_assistant_turn,
    append_user_turn,
    clear_history,
    get_conversation_history,
    get_display_turns,
)
from web.app.dependencies import require_login
import bleach
import markdown as md
from markupsafe import Markup

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat")
templates = Jinja2Templates(directory="web/app/templates")

def render_markdown(text: str) -> Markup:
    if not text:
        return Markup("")
    html = md.markdown(text, extensions=["extra", "nl2br"])
    clean = bleach.clean(html, tags=_ALLOWED_TAGS, attributes=_ALLOWED_ATTRS)
    return Markup(clean)


templates.env.filters["render_markdown"] = render_markdown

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


@router.post("/{assistant_id}/clear")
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


@router.post("/{assistant_id}/stream")
def chat_stream(
    request: Request,
    assistant_id: str,
    message: str = Form(...),
    _user_id: str = Depends(require_login),
):
    """Streaming version of chat_ask, called by the page's JavaScript.

    Server-Sent Events: one `data: {json}` line per event (status /
    token / final / error - see app/graph/streaming.py). The finished
    answer is saved to chat_turns from the `final` event, exactly as
    chat_ask does, so follow-up questions keep working. `final` also
    carries `answer_html`: the answer rendered through the same
    sanitising markdown filter the page uses, so the browser never
    builds HTML from raw model text.

    chat_ask below is untouched and remains the no-JavaScript fallback.
    """
    try:
        get_assistant(assistant_id)
    except ValueError:
        return JSONResponse({"error": "Unknown assistant."}, status_code=404)

    message = message.strip()
    if not message:
        return JSONResponse({"error": "Message is empty."}, status_code=400)

    session_id = chat_session_id(request)
    try:
        history = get_conversation_history(session_id, assistant_id)
        append_user_turn(session_id, assistant_id, message)
    except Exception:
        logger.exception("chat_stream: could not read/write conversation history")
        return JSONResponse(
            {"error": "Could not load the conversation. Please try again."}, status_code=503
        )

    def event_stream():
        # NOTE: calls stream_answer (the SOP pipeline) directly. When a
        # second assistant exists, move this into AssistantConfig the
        # same way build_graph is.
        for event in stream_answer(message, history):
            if event["type"] == "final":
                try:
                    append_assistant_turn(
                        session_id,
                        assistant_id,
                        content=event["answer"],
                        confidence=event["confidence"],
                        sources=event["sources"],
                        intention=event["intention"],
                    )
                except Exception:
                    # The user already has the answer on screen; losing the
                    # history row only affects later follow-ups. Log, don't fail.
                    logger.exception("chat_stream: could not save assistant turn")
                event = {**event, "answer_html": str(render_markdown(event["answer"]))}
            yield _sse(event)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/{assistant_id}")
def chat_ask(
    request: Request,
    assistant_id: str,
    message: str = Form(...),
    _user_id: str = Depends(require_login),
):
    try:
        assistant = get_assistant(assistant_id)
    except ValueError:
        return RedirectResponse(url="/", status_code=303)

    session_id = chat_session_id(request)
    message = message.strip()

    error = None
    if message:
        history = get_conversation_history(session_id, assistant_id)
        append_user_turn(session_id, assistant_id, message)

        try:
            graph = assistant.build_graph()
            result = graph.invoke(
                {"user_message": message, "conversation_history": history}
            )
            append_assistant_turn(
                session_id,
                assistant_id,
                content=result.get("answer", ""),
                confidence=result.get("confidence"),
                sources=result.get("sources"),
                intention=result.get("intention"),
            )
        except Exception as exc:  # RAG call failed (Gemini/Postgres/etc.)
            error = f"Something went wrong answering that question: {exc}"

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
