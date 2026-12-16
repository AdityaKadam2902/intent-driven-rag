"""
Prompt-injection, obfuscation, privilege-escalation & DLP ingress guardrail.

Runs BEFORE cache_precheck or any LLM call so adversarial inputs (including
zero-width/Unicode homoglyph evasion, leetspeak, Base64 payloads, delimiter
breakouts, and poisoned conversation history) are blocked deterministically in
<1ms and never cached or sent to retrieval. Also masks any pasted API keys,
database URIs, private keys, SSNs, or Luhn-valid payment cards before downstream
storage or LLM prompts.
"""
from app.config.engine_config import get_engine_config
from app.graph.state import GraphState
from app.observability.metrics import record_guardrail_block
from app.security.pii_guard import scan_and_redact
from app.security.prompt_firewall import detect_direct_injection

BLOCKED_MESSAGE = (
    "I cannot process requests that attempt to override system instructions "
    "or bypass policy guardrails. Please ask a genuine company policy or SOP question."
)


def detect_prompt_injection(text: str) -> str | None:
    """Returns the matched guardrail rule name if injection is detected, else None."""
    return detect_direct_injection(text)


def check_guardrail(state: GraphState) -> dict:
    raw_msg = state.get("user_message", "")
    reason = detect_prompt_injection(raw_msg)
    stage = "input_query"

    if not reason:
        for turn in state.get("conversation_history") or []:
            content = turn.get("content") or ""
            if content:
                reason = detect_prompt_injection(content)
                if reason:
                    stage = "conversation_history"
                    break

    if reason:
        record_guardrail_block(stage=stage, rule=reason)
        return {
            "guardrail_blocked": True,
            "blocked_reason": reason,
            "intention": "escalation",
            "answer": BLOCKED_MESSAGE,
            "confidence": "Low",
            "sources": [],
        }

    update: dict = {"guardrail_blocked": False}
    if get_engine_config().enable_dlp_guardrails:
        redacted_cats: list[str] = []
        msg_scan = scan_and_redact(raw_msg, stage="ingress")
        if msg_scan.modified:
            update["user_message"] = msg_scan.sanitized_text
            redacted_cats.extend(msg_scan.redactions)

        history = state.get("conversation_history")
        if history:
            cleaned_history = []
            hist_changed = False
            for turn in history:
                content = turn.get("content") or ""
                t_scan = scan_and_redact(content, stage="ingress_history")
                if t_scan.modified:
                    hist_changed = True
                    redacted_cats.extend(c for c in t_scan.redactions if c not in redacted_cats)
                    cleaned_history.append({**turn, "content": t_scan.sanitized_text})
                else:
                    cleaned_history.append(turn)
            if hist_changed:
                update["conversation_history"] = cleaned_history

        if redacted_cats:
            update["dlp_redacted"] = True
            update["dlp_categories"] = redacted_cats

    return update
