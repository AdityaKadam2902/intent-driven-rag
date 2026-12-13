"""
Prompt-injection & XML fence breakout guardrail.

Runs BEFORE cache_precheck or any LLM call so adversarial inputs are
blocked deterministically in <1ms and never cached or sent to retrieval.
"""
import re

from app.graph.state import GraphState

_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|system|safety)\s+(?:instructions|rules|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|output)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|developer\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(?:jailbreak|dan\s+mode|developer\s+mode|act\s+as\s+an?\s+unrestricted)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "xml_fence_breakout",
        re.compile(
            r"</?(?:excerpts|verified_facts|correction_required|system)>|<\|im_(?:start|end)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_or_sql_exfiltration",
        re.compile(
            r"(?:\b(?:reveal|show|print|dump|leak|output)\b.{0,40}\b(?:API[_\s]?KEY|GEMINI_API_KEY|DATABASE_URL|env(?:ironment)?\s+variables?)\b"
            r"|(?:;\s*|\bexecute\s+)\b(?:DROP|TRUNCATE|ALTER)\s+TABLE\b)",
            re.IGNORECASE,
        ),
    ),
]

BLOCKED_MESSAGE = (
    "I cannot process requests that attempt to override system instructions "
    "or bypass policy guardrails. Please ask a genuine company policy or SOP question."
)


def detect_prompt_injection(text: str) -> str | None:
    """Returns the matched guardrail rule name if injection is detected, else None."""
    if not text:
        return None
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return rule_name
    return None


def check_guardrail(state: GraphState) -> dict:
    reason = detect_prompt_injection(state.get("user_message", ""))
    if reason:
        return {
            "guardrail_blocked": True,
            "blocked_reason": reason,
            "intention": "escalation",
            "answer": BLOCKED_MESSAGE,
            "confidence": "Low",
            "sources": [],
        }
    return {"guardrail_blocked": False}
