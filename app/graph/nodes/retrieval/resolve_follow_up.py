"""
Follow-up resolution - rewrites context-dependent queries using the
sliding multi-turn conversation window so 3+ turn chains retain context.
"""
from google.genai import types
from pydantic import BaseModel, Field

from app.config.engine_config import get_engine_config
from app.graph.nodes.routing.history_utils import format_recent_history
from app.graph.state import GraphState
from app.llm.gemini import DEFAULT_MODEL, generate_content_safe
from app.reliability.circuit_breaker import CircuitOpenError


class ResolvedQuery(BaseModel):
    resolved_query: str = Field(
        description="The follow-up question rewritten as a standalone "
        "question, incorporating all necessary context from the "
        "conversation so it can be searched on its own."
    )


RESOLVE_PROMPT = """The user sent a follow-up message that relies on context from the recent conversation. Rewrite it as a complete, standalone question that can be searched without needing the conversation history.

Recent conversation:
{recent_history}

Follow-up message: {message}

Rewrite the follow-up as a complete, standalone question.
"""


def resolve_follow_up(state: GraphState) -> dict:
    recent_history = format_recent_history(state.get("conversation_history", []))

    if not recent_history:
        return {"resolved_query": state["user_message"]}

    try:
        response = generate_content_safe(
            model=get_engine_config().llm_model or DEFAULT_MODEL,
            contents=RESOLVE_PROMPT.format(
                recent_history=recent_history,
                message=state["user_message"],
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ResolvedQuery,
                temperature=0.0,
            ),
        )
    except CircuitOpenError:
        return {"resolved_query": state["user_message"]}

    result: ResolvedQuery = response.parsed
    return {"resolved_query": result.resolved_query}
