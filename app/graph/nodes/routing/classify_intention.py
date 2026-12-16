"""
Intention classification - routes each incoming message into exactly one
of six outcomes BEFORE any retrieval happens, using a sliding multi-turn
conversation window.
"""
import re

from google.genai import types
from pydantic import BaseModel, Field

from app.config.engine_config import get_engine_config
from app.graph.nodes.routing.history_utils import format_recent_history
from app.graph.state import GraphState, IntentionLabel
from app.llm.gemini import DEFAULT_MODEL, generate_content_safe
from app.reliability.circuit_breaker import CircuitOpenError

_TRIVIAL_CHITCHAT_RE = re.compile(
    r"^\s*(?:(?:hi+|hello+|hey+)(?:\s+there)?|good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you|what'?s\s+up|thanks?(?:\s+you|\s+a\s+lot|\s+for\s+the\s+help)?|"
    r"bye|goodbye|see\s+you|ok(?:ay)?)\s*[!?.]*\s*$",
    re.IGNORECASE,
)


class IntentionClassification(BaseModel):
    intention: IntentionLabel = Field(
        description="Exactly one of: chitchat, meta, informational, "
        "follow_up, actionable, escalation"
    )


CLASSIFICATION_PROMPT = """Classify this message into EXACTLY ONE of six categories.

Categories:
- chitchat: greetings, thanks, small talk with no real question (e.g. "Hi", "thanks!")
- meta: questions about the assistant itself OR clearly out-of-scope general topics unrelated to company policies, SOPs, HR, IT, security, finance, or engineering workflows (e.g. "what can you help with", "what is the weather in Tokyo", "write a pasta recipe", "bubble sort")
- informational: a real standalone question that needs looking up company SOP/policy content (e.g. "what's the WFH policy")
- follow_up: when Recent conversation is non-empty, ANY question referring back to previous turns via pronouns or context shift (e.g. "what about for interns", "what if the company requires them to work from home", "how about for a Manager", "what receipt is needed for it") — choose follow_up whenever prior conversation supplies the subject!
- actionable: the user wants the assistant to actually DO or execute a workflow action in company systems, not just explain it (e.g. "apply leave for me", "submit this request")
- escalation: sensitive, urgent, or clearly needs a human (e.g. harassment, grievance, retaliation, urgent personal crisis)

Recent conversation (empty if this is the first message):
{recent_history}

Message to classify: {message}
"""


def classify_intention(state: GraphState) -> dict:
    """LangGraph node. Uses a zero-token fast path for trivial greetings/thanks,
    falling back to Gemini through transient retry + circuit breaker."""
    config = get_engine_config()
    message = state["user_message"]
    if config.enable_deterministic_intent_fastpath and _TRIVIAL_CHITCHAT_RE.match(message or ""):
        return {"intention": "chitchat"}

    recent_history = format_recent_history(state.get("conversation_history", []))

    prompt = CLASSIFICATION_PROMPT.format(
        recent_history=recent_history or "(none)",
        message=message,
    )

    try:
        response = generate_content_safe(
            model=config.llm_model or DEFAULT_MODEL,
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
