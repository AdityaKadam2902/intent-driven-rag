"""
Intention classification - routes each incoming message into exactly one
of six outcomes BEFORE any retrieval happens, using a sliding multi-turn
conversation window.
"""
from google.genai import types
from pydantic import BaseModel, Field

from app.graph.nodes.routing.history_utils import format_recent_history
from app.graph.state import GraphState, IntentionLabel
from app.llm.gemini import DEFAULT_MODEL, generate_content_safe
from app.reliability.circuit_breaker import CircuitOpenError


class IntentionClassification(BaseModel):
    intention: IntentionLabel = Field(
        description="Exactly one of: chitchat, meta, informational, "
        "follow_up, actionable, escalation"
    )


CLASSIFICATION_PROMPT = """Classify this message into EXACTLY ONE of six categories.

Categories:
- chitchat: greetings, thanks, small talk with no real question (e.g. "Hi", "thanks!")
- meta: questions about the assistant itself, not about company SOPs (e.g. "what can you help with", "how confident are you")
- informational: a real question that needs looking up company SOP/policy content (e.g. "what's the WFH policy")
- follow_up: a question that only makes sense by referring to the recent conversation (e.g. "what about for interns" right after a question about leave)
- actionable: the user wants the assistant to actually DO or execute a workflow action in company systems, not just explain it (e.g. "apply leave for me", "submit this request")
- escalation: sensitive, urgent, or clearly needs a human (e.g. harassment, grievance, urgent personal crisis)

Recent conversation (empty if this is the first message):
{recent_history}

Message to classify: {message}
"""


def classify_intention(state: GraphState) -> dict:
    """LangGraph node. Calls the LLM once through transient retry +
    circuit breaker, and returns a state update with the intention."""
    recent_history = format_recent_history(state.get("conversation_history", []))

    prompt = CLASSIFICATION_PROMPT.format(
        recent_history=recent_history or "(none)",
        message=state["user_message"],
    )

    try:
        response = generate_content_safe(
            model=DEFAULT_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=IntentionClassification,
                temperature=0.0,
            ),
        )
    except CircuitOpenError:
        return {"intention": "informational"}

    result: IntentionClassification = response.parsed
    return {"intention": result.intention}
